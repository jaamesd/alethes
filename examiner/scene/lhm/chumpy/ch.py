"""Just enough of chumpy to read FLAME's pickles: an array holder."""
import numpy as np


class Ch:
    def __setstate__(self, d):
        self.__dict__.update(d)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.x, dtype=dtype)

    def __getitem__(self, i):
        return np.asarray(self.x)[i]

    shape = property(lambda s: np.asarray(s.x).shape)
