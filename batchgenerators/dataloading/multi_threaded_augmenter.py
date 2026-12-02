# Copyright 2021 Division of Medical Image Computing, German Cancer Research Center (DKFZ)
# and Applied Computer Vision Lab, Helmholtz Imaging Platform
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import traceback
from typing import List, Union
import threading
from multiprocessing import Process, Queue
from queue import Queue as thrQueue, Full, Empty
import numpy as np
import sys
import logging
from multiprocessing import Event
from time import sleep, time
from threadpoolctl import threadpool_limits

from batchgenerators.dataloading.nondet_multi_threaded_augmenter import pin_memory_of_all_eligible_items_in_dict, \
    init_worker, ParentWatch

try:
    import torch
except ImportError:
    torch = None

logger = logging.getLogger(__name__)


def producer(queue, data_loader, transform, thread_id, seed, abort_event,
             pause_event=None, wait_time: float = 0.002):
    init_worker(seed)
    data_loader.set_thread_id(thread_id)
    item = None
    parent = ParentWatch()

    try:
        while not abort_event.is_set():
            # Nobody reads the queue once the parent is gone, so don't let the exit wait for the queue's feeder thread
            # either.
            if parent.parent_died():
                queue.cancel_join_thread()
                return

            # When paused, hold any in-flight item and stop interacting with the
            # queue. This guarantees no new bytes hit the pipe after pause is
            # observed, which is what _finish() relies on for safe shutdown.
            if pause_event is not None and pause_event.is_set():
                sleep(wait_time)
                continue

            if item is None:
                try:
                    item = next(data_loader)
                    if transform is not None:
                        item = transform(**item)
                except StopIteration:
                    item = "end"

            try:
                queue.put(item, timeout=wait_time)
                item = None
            except Full:
                pass  # loop; abort/pause are re-checked at top
    except KeyboardInterrupt:
        abort_event.set()
        return
    except Exception as e:
        print("Exception in background worker %d:\n" % thread_id, e)
        traceback.print_exc()
        abort_event.set()
        return


def results_loop(in_queues: List[Queue], out_queue: thrQueue, abort_event: Event, pin_memory: bool,
                 gpu: Union[int, None], wait_time: float, worker_list: list):
    do_pin_memory = torch is not None and pin_memory and gpu is not None and torch.cuda.is_available()

    if do_pin_memory:
        print('using pin_memory on device', gpu)
        torch.cuda.set_device(gpu)

    item = None
    queue_ctr = 0
    end_ctr = 0

    while True:
        # if abort_event is set we need to clean up. This is where it hangs sometimes, so it makes sense to drain all
        # the incoming queues and ignore all the errors occuring during this process.
        try:
            if abort_event.is_set():
                return

            # Check that all workers are still alive — but only when we haven't
            # started a graceful shutdown. During shutdown workers exit cleanly,
            # which would otherwise trip the RuntimeError below.
            if not abort_event.is_set() and not all([i.is_alive() for i in worker_list]):
                abort_event.set()
                raise RuntimeError("One or more background workers are no longer alive. Exiting. Please check the print"
                                   " statements above for the actual error message")

            # if we don't have an item we need to fetch it first. Round-robin across the worker queues to keep the
            # batch ordering deterministic; block on the current queue for up to wait_time so we don't busy-wait.
            if item is None:
                current_queue = in_queues[queue_ctr % len(in_queues)]
                try:
                    item = current_queue.get(timeout=wait_time)
                except Empty:
                    continue  # retry the same queue; abort_event re-checked at top of loop
                except Exception:
                    # A worker can still put a batch during shutdown and exit right after. Torch tensors are unpickled
                    # by fetching their file descriptor from the sending process, so that batch may fail to load. It
                    # would be discarded anyway.
                    if abort_event.is_set():
                        return
                    raise
                # if we do pin memory, do it now, otherwise skip this. The isinstance(dict) guard keeps the 'end'
                # string sentinel from reaching the pinning logic.
                if do_pin_memory:
                    if isinstance(item, dict):
                        item = pin_memory_of_all_eligible_items_in_dict(item)
                queue_ctr += 1

                if isinstance(item, str) and item == 'end':
                    end_ctr += 1
                if end_ctr == len(in_queues):
                    end_ctr = 0
                    queue_ctr = 0

            # we only arrive here if item is not None. Now put item in to the out_queue
            try:
                out_queue.put(item, timeout=wait_time)
                item = None
            except Full:
                continue  # abort_event is re-checked at top of loop
        except KeyboardInterrupt:
            abort_event.set()
            raise KeyboardInterrupt
        except Exception:
            # the main thread only watches abort_event, without it next() would wait for batches forever
            abort_event.set()
            raise


class MultiThreadedAugmenter(object):
    """ Makes your pipeline multi threaded. Yeah!
    If seeded we guarantee that batches are retunred in the same order and with the same augmentation every time this
    is run. This is realized internally by using une queue per worker and querying the queues one ofter the other.
    Args:
        data_loader (generator or DataLoaderBase instance): Your data loader. Must have a .next() function and return
        a dict that complies with our data structure
        transform (Transform instance): Any of our transformations. If you want to use multiple transformations then
        use our Compose transform! Can be None (in that case no transform will be applied)
        num_processes (int): number of processes
        num_cached_per_queue (int): number of batches cached per process (each process has its own
        multiprocessing.Queue). We found 2 to be ideal.
        seeds (list of int): one seed for each worker. Must have len(num_processes).
        If None, every worker seeds itself from the OS and runs are not reproducible
        pin_memory (bool): set to True if all torch tensors in data_dict are to be pinned. Pytorch only.
        timeout (int): How long do we wait for the background workers to do stuff? If timeout seconds have passed and
        self.__get_next_item still has not gotten an item from the workers we will perform a check whether all
        background workers are still alive. If all are alive we wait, if not we set the abort flag.
        wait_time (float): timeout in seconds of the blocking queue calls in the main process and the workers. A
        waiting call returns as soon as a batch arrives, so this does not limit throughput; it sets how often idle
        loops wake up to check for abort, pause and dead workers. Values below 0.0001 are raised to 0.0001 (0 would
        make every loop busy-wait, which is much slower). Default is 0.002
    """

    def __init__(self, data_loader, transform, num_processes, num_cached_per_queue=2, seeds=None, pin_memory=False,
                 timeout=10, wait_time=0.002):
        self.timeout = timeout
        self.pin_memory = pin_memory
        self.transform = transform
        if seeds is not None:
            assert len(seeds) == num_processes
        else:
            seeds = [None] * num_processes
        self.seeds = seeds
        self.generator = data_loader
        self.num_processes = num_processes
        self.num_cached_per_queue = num_cached_per_queue
        self._queues = []
        self._processes = []
        self._end_ctr = 0
        self._queue_ctr = 0
        self.pin_memory_thread = None
        self.pin_memory_queue = None
        self.abort_event = Event()
        self.pause_event = Event()
        # timeout of the blocking queue calls; 0 would make them non-blocking and every loop busy-wait
        self.wait_time = max(wait_time, 1e-4)
        self.was_initialized = False

    def __iter__(self):
        return self

    def next(self):
        return self.__next__()

    def __get_next_item(self):
        while True:
            if self.abort_event.is_set():
                self._finish()
                raise RuntimeError("A background worker or the thread collecting their batches failed. Exiting. Please "
                                   "check the output above for the actual error message")

            try:
                return self.pin_memory_queue.get(timeout=self.wait_time)
            except Empty:
                continue  # abort_event re-checked at top of loop

    def __next__(self):
        if not self.was_initialized:
            self._start()

        try:
            item = self.__get_next_item()

            while isinstance(item, str) and (item == "end"):
                self._end_ctr += 1
                if self._end_ctr == self.num_processes:
                    self._end_ctr = 0
                    self._queue_ctr = 0
                    logger.debug("MultiThreadedGenerator: finished data generation")
                    raise StopIteration

                item = self.__get_next_item()

            return item

        except KeyboardInterrupt:
            logger.error("MultiThreadedGenerator: caught exception: {}".format(sys.exc_info()))
            self.abort_event.set()
            self._finish()
            raise KeyboardInterrupt

    def _start(self):
        if not self.was_initialized:
            self._finish()
            self.abort_event.clear()
            self.pause_event.clear()

            logger.debug("starting workers")
            self._queue_ctr = 0
            self._end_ctr = 0

            if hasattr(self.generator, 'was_initialized'):
                self.generator.was_initialized = False

            with threadpool_limits(limits=1, user_api="blas"):
                for i in range(self.num_processes):
                    self._queues.append(Queue(self.num_cached_per_queue))
                    self._processes.append(Process(target=producer, args=(
                        self._queues[i], self.generator, self.transform, i, self.seeds[i],
                        self.abort_event, self.pause_event, self.wait_time)))
                    self._processes[-1].daemon = True
                    self._processes[-1].start()

            if torch is not None and torch.cuda.is_available():
                gpu = torch.cuda.current_device()
            else:
                gpu = None

            # more caching = more performance. But don't cache too much or your RAM will hate you
            self.pin_memory_queue = thrQueue(max(3, self.num_cached_per_queue * self.num_processes // 2))

            self.pin_memory_thread = threading.Thread(target=results_loop, args=(
                self._queues, self.pin_memory_queue, self.abort_event, self.pin_memory, gpu, self.wait_time,
                self._processes))

            self.pin_memory_thread.daemon = True
            self.pin_memory_thread.start()

            self.was_initialized = True
        else:
            logger.debug("MultiThreadedGenerator Warning: start() has been called but it has already been "
                         "initialized previously")

    def _finish(self, timeout=10, force=False):
        """Shut down workers and the pin-memory thread.

        Graceful path (force=False):
          pause producers -> abort everyone -> join pin_memory_thread ->
          drain pin_memory_queue -> drain _queues while joining workers ->
          terminate stragglers -> final drain -> close queues.

        Force path (force=True): skip the producer pause and rely on
        abort + terminate fallback. Used by __del__ where the interpreter
        may already be tearing down multiprocessing.
        """
        if not self.was_initialized and len(self._processes) == 0:
            return

        # 1. Stop producers from initiating new puts. Existing in-flight puts
        #    are still allowed to land; we drain them below.
        if not force and self.pause_event is not None:
            self.pause_event.set()

        # 2. Signal everyone to exit.
        self.abort_event.set()

        # 3. Join pin_memory_thread first so it stops refilling
        #    pin_memory_queue before we drain that queue.
        if self.pin_memory_thread is not None:
            self.pin_memory_thread.join(timeout=timeout)

        # 4. Drain pin_memory_queue. Safe now: pin_memory_thread is dead and
        #    producers cannot reach it. Dropping items releases torch
        #    shared-memory refs via refcount.
        if self.pin_memory_queue is not None:
            while not self.pin_memory_queue.empty():
                try:
                    self.pin_memory_queue.get_nowait()
                except Exception:
                    break

        # 5. Drain _queues in a loop while joining workers. Workers' Queue
        #    feeder threads need pipe space to flush before the worker
        #    process can fully exit; draining concurrently unblocks them.
        if len(self._processes) > 0:
            logger.debug("MultiThreadedGenerator: shutting down workers...")
            deadline = time() + timeout
            drain_tick = max(self.wait_time, 0.01)
            while time() < deadline and any(p.is_alive() for p in self._processes):
                for q in self._queues:
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except Exception:
                            break
                sleep(drain_tick)

            # 6. Anyone still alive past the deadline gets terminated.
            for p in self._processes:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=1.0)

            # 7. Final drain — catches residual bytes that feeder threads
            #    pushed onto the pipe during their own shutdown.
            for q in self._queues:
                while not q.empty():
                    try:
                        q.get_nowait()
                    except Exception:
                        break

            # 8. Close queues.
            for q in self._queues:
                q.close()
                q.join_thread()

        self._queues = []
        self._processes = []
        self.pin_memory_queue = None
        self.pin_memory_thread = None
        self._end_ctr = 0
        self._queue_ctr = 0
        self.was_initialized = False

    def restart(self):
        self._finish()
        self._start()

    def __del__(self, _is_finalizing=sys.is_finalizing):
        # At interpreter exit, multiprocessing's exit handler has already terminated the (daemonic) workers, and module
        # globals that _finish and the logger need may be torn down already. Nothing is left to clean up, so don't try
        # (it only printed an "Exception ignored in __del__" traceback). _is_finalizing is bound at definition time.
        if _is_finalizing():
            return
        logger.debug("MultiThreadedGenerator: destructor was called")
        # Not shutting down, but the caller may not have finished us: take the fast path with a short timeout.
        self._finish(timeout=2, force=True)
