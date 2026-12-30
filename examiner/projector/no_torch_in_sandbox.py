"""Inside a sandbox that forbids shared memory, loading torch's libomp aborts Python and macOS shows a crash popup. Refuse the import instead.
Lives in projector/.venv's site-packages, beside a .pth file that imports it."""
import sys


class _Refuse:
    def find_spec(self, name, path=None, target=None):
        if name == "torch":
            import _posixshmem
            import os
            try:
                # one empty object, kept and used again
                os.close(_posixshmem.shm_open("/alethes_probe", os.O_CREAT | os.O_RDWR, mode=0o600))
            except OSError as e:
                raise ImportError(f"torch would crash in this sandbox, which has no shared memory ({e}); run this outside it") from None
        return None


sys.meta_path.insert(0, _Refuse())
