/**
 * OPFS Streaming Writer & Dedicated Worker Handler
 * ------------------------------------------------
 * Pure, cycle-free leaf module providing bounded-memory streaming writes to
 * the Origin Private File System (OPFS), with an injected-handle hook for
 * deterministic unit tests and a bounded in-memory fallback when OPFS is
 * unavailable.
 *
 * Enforces an iOS Jetsam safety ceiling of 150 MiB (< 260 MiB process limit)
 * with a 4 MiB default ring-buffer flush threshold.
 */

export const OPFS_MEMORY_CEILING_BYTES = 150 * 1024 * 1024; // 150 MiB
export const IOS_JETSAM_LIMIT_BYTES = 260 * 1024 * 1024; // 260 MiB
export const DEFAULT_OPFS_FLUSH_THRESHOLD_BYTES = 4 * 1024 * 1024; // 4 MiB

export interface OpfsAccessHandleLike {
  write(
    buffer: BufferSource | Uint8Array,
    options?: { at?: number }
  ): number | Promise<number | void> | void;
  flush?(): void | Promise<void>;
  close(): void | Promise<void>;
  getSize?(): number | Promise<number>;
  truncate?(newSize: number): void | Promise<void>;
  getFile?(): Promise<Blob>;
}

export interface OpfsStreamingWriterOptions {
  flushThresholdBytes?: number;
  maxMemoryBytes?: number;
  handle?: OpfsAccessHandleLike;
}

export interface OpfsWriterStats {
  totalBytesWritten: number;
  currentBufferedBytes: number;
  peakBufferedBytes: number;
  flushCount: number;
  memoryCeilingBytes: number;
}

export interface OpfsFinalizeResult {
  filename: string;
  totalBytesWritten: number;
  peakBufferedBytes: number;
  flushCount: number;
  usedOpfs: boolean;
}

export type OpfsWriterWorkerCommand =
  | 'init'
  | 'writeChunk'
  | 'finalize'
  | 'abort'
  | 'getStats'
  | 'getFinalizedFile';

export interface OpfsWriterWorkerRequest {
  id?: string | number;
  type: OpfsWriterWorkerCommand;
  filename?: string;
  options?: OpfsStreamingWriterOptions;
  chunk?: Uint8Array | ArrayBuffer;
  offset?: number;
}

export interface OpfsWriterWorkerResponse {
  id?: string | number;
  type: OpfsWriterWorkerCommand;
  ok: boolean;
  result?: unknown;
  error?: string;
}

export interface WorkerMessageScopeLike {
  onmessage: ((event: MessageEvent<OpfsWriterWorkerRequest>) => void) | null;
  postMessage(message: OpfsWriterWorkerResponse): void;
}

type WriterLifecycleState = 'idle' | 'initialized' | 'finalized' | 'aborted';

function toArrayBufferBackedView(buffer: BufferSource | Uint8Array): Uint8Array<ArrayBuffer> {
  const view =
    buffer instanceof Uint8Array
      ? buffer
      : ArrayBuffer.isView(buffer)
        ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
        : new Uint8Array(buffer);
  const copy = new Uint8Array(view.byteLength);
  copy.set(view);
  return copy;
}

function wrapWritableAsAccessHandle(
  writable: FileSystemWritableFileStream,
  fileHandle?: FileSystemFileHandle
): OpfsAccessHandleLike {
  let cursor = 0;
  return {
    async write(
      buffer: BufferSource | Uint8Array,
      options?: { at?: number }
    ): Promise<number> {
      const payload = toArrayBufferBackedView(buffer);
      const position = options?.at ?? cursor;
      await writable.write({
        type: 'write',
        position,
        data: payload,
      });
      cursor = position + payload.byteLength;
      return payload.byteLength;
    },
    async flush(): Promise<void> {
      // FileSystemWritableFileStream commits pending writes on close().
    },
    async close(): Promise<void> {
      await writable.close();
    },
    ...(fileHandle
      ? {
          getFile: (): Promise<Blob> => fileHandle.getFile(),
        }
      : {}),
  };
}

export class OpfsStreamingWriter {
  private state: WriterLifecycleState = 'idle';
  private filename = '';
  private flushThresholdBytes = DEFAULT_OPFS_FLUSH_THRESHOLD_BYTES;
  private maxMemoryBytes = OPFS_MEMORY_CEILING_BYTES;
  private handle: OpfsAccessHandleLike | null = null;
  private opfsFileHandle: FileSystemFileHandle | null = null;
  private injectedGetFile: (() => Promise<Blob>) | null = null;
  private dirHandle: FileSystemDirectoryHandle | null = null;
  private usedOpfs = false;

  private bufferedChunks: Uint8Array[] = [];
  private bufferStartOffset = 0;
  private currentBufferedBytes = 0;
  private peakBufferedBytes = 0;
  private totalBytesWritten = 0;
  private flushCount = 0;
  private writeCursor = 0;

  // Bounded resizable buffer for non-OPFS fallback mode (supports positional offsets).
  private memoryBuffer: Uint8Array = new Uint8Array(0);
  private memoryLogicalLength = 0;
  private finalizedFallbackBlob: Blob | null = null;

  private opQueue: Promise<void> = Promise.resolve();

  private enqueue<T>(task: () => Promise<T>): Promise<T> {
    const run = this.opQueue.then(task, task);
    this.opQueue = run.then(
      () => undefined,
      () => undefined
    );
    return run;
  }

  private assertInitialized(): void {
    if (this.state === 'idle') {
      throw new Error('OpfsStreamingWriter has not been initialized.');
    }
    if (this.state === 'finalized') {
      throw new Error('OpfsStreamingWriter has already been finalized.');
    }
    if (this.state === 'aborted') {
      throw new Error('OpfsStreamingWriter has been aborted.');
    }
  }

  private updatePeakBuffered(candidateBytes: number): void {
    if (candidateBytes > this.peakBufferedBytes) {
      this.peakBufferedBytes = candidateBytes;
    }
  }

  private async flushBufferedToHandle(): Promise<void> {
    if (!this.usedOpfs || !this.handle || this.currentBufferedBytes === 0) {
      return;
    }

    let payload: Uint8Array;
    if (this.bufferedChunks.length === 1) {
      payload = this.bufferedChunks[0];
    } else {
      payload = new Uint8Array(this.currentBufferedBytes);
      let pos = 0;
      for (const part of this.bufferedChunks) {
        payload.set(part, pos);
        pos += part.byteLength;
      }
    }

    const writeAt = this.bufferStartOffset;
    await this.handle.write(payload, { at: writeAt });

    // Only clear buffered chunks and advance counters after handle.write() succeeds.
    this.bufferedChunks = [];
    this.currentBufferedBytes = 0;
    this.flushCount += 1;
    this.bufferStartOffset = this.writeCursor;
  }

  async init(
    filename: string,
    options?: OpfsStreamingWriterOptions
  ): Promise<void> {
    return this.enqueue(async () => {
      if (this.state === 'initialized') {
        throw new Error(
          'OpfsStreamingWriter is already initialized. Finalize or abort before re-initializing.'
        );
      }
      if (!filename || typeof filename !== 'string' || filename.trim().length === 0) {
        throw new Error('A non-empty filename is required to initialize OpfsStreamingWriter.');
      }

      const requestedMaxMemory = options?.maxMemoryBytes ?? OPFS_MEMORY_CEILING_BYTES;
      if (!Number.isFinite(requestedMaxMemory) || requestedMaxMemory <= 0) {
        throw new Error('maxMemoryBytes must be a positive finite number.');
      }
      const enforcedMaxMemory = Math.min(requestedMaxMemory, OPFS_MEMORY_CEILING_BYTES);

      const requestedThreshold =
        options?.flushThresholdBytes ?? DEFAULT_OPFS_FLUSH_THRESHOLD_BYTES;
      if (!Number.isFinite(requestedThreshold) || requestedThreshold <= 0) {
        throw new Error('flushThresholdBytes must be a positive finite number.');
      }
      const enforcedThreshold = Math.min(requestedThreshold, enforcedMaxMemory);

      this.filename = filename.trim();
      this.maxMemoryBytes = enforcedMaxMemory;
      this.flushThresholdBytes = enforcedThreshold;
      this.handle = null;
      this.opfsFileHandle = null;
      this.injectedGetFile = null;
      this.dirHandle = null;
      this.usedOpfs = false;

      this.bufferedChunks = [];
      this.bufferStartOffset = 0;
      this.currentBufferedBytes = 0;
      this.peakBufferedBytes = 0;
      this.totalBytesWritten = 0;
      this.flushCount = 0;
      this.writeCursor = 0;
      this.memoryBuffer = new Uint8Array(0);
      this.memoryLogicalLength = 0;
      this.finalizedFallbackBlob = null;

      if (options?.handle) {
        this.handle = options.handle;
        this.injectedGetFile =
          typeof options.handle.getFile === 'function'
            ? (): Promise<Blob> => options.handle!.getFile!()
            : null;
        this.usedOpfs = true;
        this.state = 'initialized';
        return;
      }

      if (
        typeof navigator !== 'undefined' &&
        navigator.storage &&
        typeof navigator.storage.getDirectory === 'function'
      ) {
        try {
          const root = await navigator.storage.getDirectory();
          const fileHandle = await root.getFileHandle(this.filename, {
            create: true,
          });

          if (typeof fileHandle.createSyncAccessHandle === 'function') {
            try {
              this.handle = await fileHandle.createSyncAccessHandle();
              this.opfsFileHandle = fileHandle;
              this.dirHandle = root;
              this.usedOpfs = true;
            } catch {
              // SyncAccessHandle may be unavailable on main thread; try createWritable.
            }
          }

          if (!this.handle && typeof fileHandle.createWritable === 'function') {
            const writable = await fileHandle.createWritable();
            this.handle = wrapWritableAsAccessHandle(writable, fileHandle);
            this.opfsFileHandle = fileHandle;
            this.dirHandle = root;
            this.usedOpfs = true;
          }
        } catch {
          // Fall back to bounded in-memory mode when OPFS is unavailable or restricted.
          this.handle = null;
          this.opfsFileHandle = null;
          this.dirHandle = null;
          this.usedOpfs = false;
        }
      }

      this.state = 'initialized';
    });
  }

  async writeChunk(chunk: Uint8Array, offset?: number): Promise<void> {
    return this.enqueue(async () => {
      this.assertInitialized();

      if (!(chunk instanceof Uint8Array)) {
        throw new Error('writeChunk requires a Uint8Array.');
      }
      if (offset !== undefined && (!Number.isFinite(offset) || offset < 0)) {
        throw new Error('writeChunk offset must be a non-negative finite number.');
      }

      if (chunk.byteLength === 0) {
        return;
      }

      if (chunk.byteLength > this.maxMemoryBytes) {
        throw new Error(
          `Chunk size (${chunk.byteLength} bytes) exceeds memory ceiling (${this.maxMemoryBytes} bytes).`
        );
      }

      const targetOffset = offset ?? this.writeCursor;

      if (!this.usedOpfs) {
        // Bounded in-memory fallback: sparse/positional write into resizable buffer.
        const requiredSize = targetOffset + chunk.byteLength;
        if (requiredSize > this.maxMemoryBytes) {
          throw new Error(
            `Memory ceiling exceeded: required ${requiredSize} > ${this.maxMemoryBytes} bytes.`
          );
        }

        if (requiredSize > this.memoryBuffer.byteLength) {
          const nextCapacity = Math.min(
            this.maxMemoryBytes,
            Math.max(requiredSize, this.memoryBuffer.byteLength * 2)
          );
          const nextBuffer = new Uint8Array(nextCapacity);
          if (this.memoryLogicalLength > 0) {
            nextBuffer.set(this.memoryBuffer.subarray(0, this.memoryLogicalLength));
          }
          this.memoryBuffer = nextBuffer;
        }

        this.memoryBuffer.set(chunk, targetOffset);
        this.memoryLogicalLength = Math.max(this.memoryLogicalLength, requiredSize);
        this.currentBufferedBytes = this.memoryLogicalLength;
        this.updatePeakBuffered(this.currentBufferedBytes);
        this.totalBytesWritten += chunk.byteLength;
        this.writeCursor = Math.max(this.writeCursor, requiredSize);
        return;
      }

      // If an explicit non-contiguous offset is provided while data is buffered, flush first.
      if (
        this.currentBufferedBytes > 0 &&
        offset !== undefined &&
        offset !== this.writeCursor
      ) {
        await this.flushBufferedToHandle();
      }

      // Enforce memory ceiling before buffering.
      if (this.currentBufferedBytes + chunk.byteLength > this.maxMemoryBytes) {
        if (this.currentBufferedBytes > 0) {
          await this.flushBufferedToHandle();
        } else {
          throw new Error(
            `Memory ceiling exceeded: buffered ${this.currentBufferedBytes} + ${chunk.byteLength} > ${this.maxMemoryBytes} bytes.`
          );
        }
      }

      // If adding this chunk would exceed flushThresholdBytes, flush existing buffer first.
      if (
        this.currentBufferedBytes > 0 &&
        this.currentBufferedBytes + chunk.byteLength > this.flushThresholdBytes
      ) {
        await this.flushBufferedToHandle();
      }

      // If the chunk itself meets or exceeds the flush threshold, write directly to OPFS.
      if (chunk.byteLength >= this.flushThresholdBytes && this.handle) {
        this.updatePeakBuffered(Math.max(this.currentBufferedBytes, chunk.byteLength));
        await this.handle.write(chunk, { at: targetOffset });
        this.flushCount += 1;
        this.totalBytesWritten += chunk.byteLength;
        this.writeCursor = Math.max(this.writeCursor, targetOffset + chunk.byteLength);
        this.bufferStartOffset = this.writeCursor;
        return;
      }

      // Otherwise buffer in the ring buffer until flushThresholdBytes is reached.
      if (this.bufferedChunks.length === 0) {
        this.bufferStartOffset = targetOffset;
      }
      const copy = new Uint8Array(chunk.byteLength);
      copy.set(chunk);
      this.bufferedChunks.push(copy);
      this.currentBufferedBytes += copy.byteLength;
      this.updatePeakBuffered(this.currentBufferedBytes);
      this.totalBytesWritten += copy.byteLength;
      this.writeCursor = Math.max(this.writeCursor, targetOffset + copy.byteLength);

      if (this.currentBufferedBytes >= this.flushThresholdBytes) {
        await this.flushBufferedToHandle();
      }
    });
  }

  async finalize(): Promise<OpfsFinalizeResult> {
    return this.enqueue(async () => {
      this.assertInitialized();

      if (this.usedOpfs && this.handle) {
        const activeHandle = this.handle;
        try {
          await this.flushBufferedToHandle();
          if (typeof activeHandle.flush === 'function') {
            await activeHandle.flush();
          }
        } finally {
          try {
            await activeHandle.close();
          } finally {
            this.handle = null;
          }
        }
      } else if (!this.usedOpfs) {
        const exactBytes = this.memoryBuffer.slice(0, this.memoryLogicalLength);
        this.finalizedFallbackBlob = new Blob([exactBytes]);
      }

      this.bufferedChunks = [];
      this.currentBufferedBytes = 0;
      this.memoryBuffer = new Uint8Array(0);
      this.memoryLogicalLength = 0;
      this.state = 'finalized';

      return {
        filename: this.filename,
        totalBytesWritten: this.totalBytesWritten,
        peakBufferedBytes: this.peakBufferedBytes,
        flushCount: this.flushCount,
        usedOpfs: this.usedOpfs,
      };
    });
  }

  async getFinalizedFile(): Promise<Blob | null> {
    return this.enqueue(async () => {
      if (this.state !== 'finalized') {
        return null;
      }
      if (this.opfsFileHandle) {
        return await this.opfsFileHandle.getFile();
      }
      if (this.injectedGetFile) {
        return await this.injectedGetFile();
      }
      return this.finalizedFallbackBlob;
    });
  }

  async abort(): Promise<void> {
    return this.enqueue(async () => {
      if (this.state === 'aborted' || this.state === 'idle') {
        this.bufferedChunks = [];
        this.currentBufferedBytes = 0;
        this.memoryBuffer = new Uint8Array(0);
        this.memoryLogicalLength = 0;
        this.finalizedFallbackBlob = null;
        this.opfsFileHandle = null;
        this.injectedGetFile = null;
        this.state = 'aborted';
        return;
      }

      this.bufferedChunks = [];
      this.currentBufferedBytes = 0;
      this.memoryBuffer = new Uint8Array(0);
      this.memoryLogicalLength = 0;
      this.finalizedFallbackBlob = null;

      if (this.handle) {
        const activeHandle = this.handle;
        try {
          if (typeof activeHandle.flush === 'function') {
            await activeHandle.flush();
          }
        } catch {
          // Best-effort flush during abort.
        }
        try {
          await activeHandle.close();
        } catch {
          // Best-effort close during abort.
        } finally {
          this.handle = null;
        }
      }

      this.opfsFileHandle = null;
      this.injectedGetFile = null;

      if (this.dirHandle && this.filename) {
        try {
          await this.dirHandle.removeEntry(this.filename);
        } catch {
          // Ignore if entry removal is unsupported or file does not exist.
        }
        this.dirHandle = null;
      }

      this.state = 'aborted';
    });
  }

  getStats(): OpfsWriterStats {
    return {
      totalBytesWritten: this.totalBytesWritten,
      currentBufferedBytes: this.currentBufferedBytes,
      peakBufferedBytes: this.peakBufferedBytes,
      flushCount: this.flushCount,
      memoryCeilingBytes: this.maxMemoryBytes,
    };
  }
}

export function attachOpfsWriterWorkerHandlers(
  targetScope?: WorkerMessageScopeLike,
  writerInstance?: OpfsStreamingWriter
): boolean {
  const isClassicWorker =
    typeof self !== 'undefined' &&
    typeof (self as unknown as { importScripts?: unknown }).importScripts === 'function';
  const isModuleWorker =
    typeof self !== 'undefined' &&
    typeof (self as unknown as { postMessage?: unknown }).postMessage === 'function' &&
    typeof window === 'undefined';
  const isDedicatedWorker = isClassicWorker || isModuleWorker;

  const scope: WorkerMessageScopeLike | undefined =
    targetScope ??
    (isDedicatedWorker ? (self as unknown as WorkerMessageScopeLike) : undefined);

  if (!scope) {
    return false;
  }

  const writer = writerInstance ?? new OpfsStreamingWriter();

  scope.onmessage = (event: MessageEvent<OpfsWriterWorkerRequest>): void => {
    const msg = event.data;
    if (!msg || typeof msg !== 'object' || !msg.type) {
      return;
    }

    const handleMessage = async (): Promise<void> => {
      try {
        switch (msg.type) {
          case 'init': {
            if (!msg.filename) {
              throw new Error('Missing filename for init message.');
            }
            await writer.init(msg.filename, msg.options);
            scope.postMessage({ id: msg.id, type: 'init', ok: true });
            break;
          }
          case 'writeChunk': {
            if (!msg.chunk) {
              throw new Error('Missing chunk for writeChunk message.');
            }
            const chunk =
              msg.chunk instanceof Uint8Array ? msg.chunk : new Uint8Array(msg.chunk);
            await writer.writeChunk(chunk, msg.offset);
            scope.postMessage({
              id: msg.id,
              type: 'writeChunk',
              ok: true,
              result: writer.getStats(),
            });
            break;
          }
          case 'finalize': {
            const result = await writer.finalize();
            scope.postMessage({
              id: msg.id,
              type: 'finalize',
              ok: true,
              result,
            });
            break;
          }
          case 'abort': {
            await writer.abort();
            scope.postMessage({ id: msg.id, type: 'abort', ok: true });
            break;
          }
          case 'getStats': {
            const result = writer.getStats();
            scope.postMessage({
              id: msg.id,
              type: 'getStats',
              ok: true,
              result,
            });
            break;
          }
          case 'getFinalizedFile': {
            const result = await writer.getFinalizedFile();
            scope.postMessage({
              id: msg.id,
              type: 'getFinalizedFile',
              ok: true,
              result,
            });
            break;
          }
          default: {
            throw new Error(`Unsupported worker command: ${String(msg.type)}`);
          }
        }
      } catch (err) {
        scope.postMessage({
          id: msg.id,
          type: msg.type,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    };

    void handleMessage();
  };

  return true;
}

attachOpfsWriterWorkerHandlers();
