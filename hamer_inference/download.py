"""Gets the released weights and keeps only the part that is needed to find hands.

    python -m hamer_inference.download [folder]

The release is one archive of 6 GB. It is read while it is downloaded and never stored.
"""
import pathlib
import pickle
import sys
import tarfile
import types
import urllib.request

import torch

URL = "https://www.cs.utexas.edu/~pavlakos/hamer/data/hamer_demo_data.tar.gz"
FILE = "hamer_weights.pt"
FOLDER = pathlib.Path(__file__).resolve().parents[1] / "weights"
_PARTS = ("backbone.", "mano_head.")


class Stopped(Exception):
    pass


class _Ignored:
    """Stands for the training settings in the checkpoint."""

    def __init__(self, *_args, **_kwargs):
        pass

    def __setstate__(self, _state):
        pass

    def __setitem__(self, _key, _value):
        pass

    def append(self, _value):
        pass


class _Reader(pickle.Unpickler):
    """Opens tensors and nothing else, so that the file cannot run anything."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return super().find_class(module, name)
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_parameter"):
            return super().find_class(module, name)
        if module == "torch" and (name.endswith("Storage") or isinstance(getattr(torch, name, None), torch.dtype)):
            return super().find_class(module, name)
        return _Ignored


_pickle = types.ModuleType("tensors_only")
_pickle.Unpickler = _Reader
_pickle.load = lambda file, **options: _Reader(file, **options).load()


def read_weights(path):
    """Name -> tensor, from the file that this module makes or from the original checkpoint."""
    try:
        data = torch.load(path, map_location="cpu", mmap=True, weights_only=False, pickle_module=_pickle)
    except (RuntimeError, pickle.UnpicklingError, EOFError) as error:
        raise ValueError(f"This is not a file with the weights of HaMeR: {path}") from error
    data = data.get("state_dict", data) if isinstance(data, dict) else {}
    weights = {name: value for name, value in data.items() if name.startswith(_PARTS)}
    if not weights:
        raise ValueError(f"This is not a file with the weights of HaMeR: {path}")
    return weights


class _Counted:
    """Tells how much of the download was read."""

    def __init__(self, stream, total, progress):
        self._stream, self._total, self._progress, self._done = stream, total, progress, 0

    def read(self, size=-1):
        data = self._stream.read(size)
        self._done += len(data)
        if self._progress(self._done, self._total) is False:
            raise Stopped()
        return data


def download(folder=FOLDER, progress=lambda done, total: None, url=URL):
    """
    Returns the path of the weights. Needs 4 GB of free space for a moment, and 1.3 GB afterwards.
    `progress(bytes read, bytes in total)` can return False to stop.
    """
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target, whole, partial = folder / FILE, folder / "hamer.ckpt.partial", folder / f"{FILE}.partial"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            stream = _Counted(response, int(response.headers.get("Content-Length") or 0), progress)
            with tarfile.open(fileobj=stream, mode="r|gz", bufsize=1 << 20) as archive:
                for member in archive:
                    if member.isfile() and pathlib.PurePosixPath(member.name).name == "hamer.ckpt":
                        source = archive.extractfile(member)
                        with open(whole, "wb") as file:
                            while block := source.read(1 << 22):
                                file.write(block)
                        break
                else:
                    raise ValueError("The archive does not contain hamer.ckpt.")
        weights = {name: value.half() if value.is_floating_point() else value.clone()
                   for name, value in read_weights(whole).items()}
        torch.save(weights, partial)
        partial.replace(target)
    finally:
        whole.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    return target


def main():
    shown = [-1]

    def show(done, total):
        percent = 100 * done // max(total, 1)
        if percent != shown[0]:
            shown[0] = percent
            print(f"\rReading the archive: {percent} % of {total / 1e9:.1f} GB", end="", flush=True)

    path = download(*sys.argv[1:2], progress=show)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
