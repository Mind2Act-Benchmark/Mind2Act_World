"""One isolated Cycles worker per episode, caching meshes between observations."""

import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

from .visuals import Visuals


def worker(pipe, folder, samples, threads):
    try:
        from .cycles import Cycles

        scene = Cycles(folder, samples, threads, pipe.recv())
        while (item := pipe.recv()) is not None:
            scene.add(*item)
        while (request := pipe.recv()) is not None:
            pipe.send(scene.render(*request))
    except EOFError:
        return
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


class Renderer:
    def __init__(self, sim, calibration, samples, threads):
        self.temp = TemporaryDirectory()
        self.visuals = Visuals(sim, Path(self.temp.name))
        self.calibration = calibration
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=worker, args=(child, self.temp.name, samples, threads), daemon=True)
        self.process.start()
        child.close()
        try:
            self.pipe.send(self.visuals.lighting())
            for item in self.visuals.objects():
                self.pipe.send(item)
            self.pipe.send(None)
        except BaseException:
            self.close()
            raise

    def render(self):
        self.pipe.send((self.visuals.frame(), self.calibration()))
        if not self.pipe.poll(300):
            raise TimeoutError("Cycles RGB capture timed out")
        result = self.pipe.recv()
        if isinstance(result, str):
            raise RuntimeError(result)
        return result

    def close(self):
        if not self.pipe.closed:
            self.pipe.close()
            self.process.join(5)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
            self.temp.cleanup()
