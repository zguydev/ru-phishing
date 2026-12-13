from collections.abc import MutableMapping
from os import PathLike
from typing import Protocol, overload

import numpy as np
from numpy.typing import ArrayLike

rcParams: MutableMapping[str, object]

class _Figure(Protocol):
    def savefig(self, fname: PathLike[str], *, bbox_inches: str) -> None: ...

class _Axes(Protocol):
    def plot(self, x: ArrayLike, y: ArrayLike, *, label: str) -> list[object]: ...
    def ecdf(
        self, x: ArrayLike, *, label: str, color: str, linewidth: float
    ) -> object: ...
    def axvline(self, x: float, *, ls: str, color: str, label: str) -> object: ...
    def set(
        self,
        *,
        xlabel: str,
        ylabel: str,
        title: str,
        xlim: tuple[float, float],
        ylim: tuple[float, float] = ...,
    ) -> list[object]: ...
    def legend(
        self, *, loc: str = ..., fontsize: float = ..., frameon: bool = ...
    ) -> object: ...

def show() -> None: ...
@overload
def subplots(*, figsize: tuple[float, float], layout: str) -> tuple[_Figure, _Axes]: ...
@overload
def subplots(
    nrows: int,
    ncols: int,
    *,
    figsize: tuple[float, float],
    layout: str = ...,
    constrained_layout: bool = ...,
) -> tuple[_Figure, np.ndarray[tuple[int, ...], np.dtype[np.object_]]]: ...
