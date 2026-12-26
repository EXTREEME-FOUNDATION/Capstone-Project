
from ipywidgets import widgets
from ipywidgets.widgets import IntProgress # Used for progress bars.
from IPython.display import clear_output, display, Image, Markdown, HTML
from tqdm.notebook import tqdm
from typing import Any

class Callback:
    def __init__(self):
        self.chain:list[Callback] = []

    def function(self, current: int, total: int, stop: bool, value: Any) -> bool:
        # This function will be called by the solver at each epoch.
        # It can be used to display progress, plot the tour, etc.
        # return True if the solver should stop, False otherwise.
        raise NotImplementedError("Abstract class!")

    def __call__(self, current: int, total: int, stop: bool, value: Any) -> bool:
        returnval = False
        for callback in self.chain:
            returnval |= callback(current, total, stop, value)
        return (self.function(current, total, stop, value) | returnval)
    def __or__(self, other):
        if not other: return self # continue if other is None for Optional chaining
        if not isinstance(other, Callback):
            raise TypeError("Can only chain Callback instances.")
        self.chain.append(other)
        return self

class ProgressBar(Callback):
    """Displays a progress bar for the solver."""
    def __init__(self, title:str|None="Progress", update_every:int|None=None, close_on_complete=False, show_immediately: bool = False, unit="days"):
        super().__init__()
        self.progress = None
        self._title = title
        self.function = self._new_function
        self.unit = unit
        self.update_every = update_every
        self.close_on_complete = close_on_complete
        if show_immediately:
            self.initialize()
        self.show_immediately = show_immediately

    @property
    def title(self) -> str|None:
        return self._title

    @title.setter
    def title(self, value: str|None):
        self._title = value
        if self.progress is not None:
            self.progress.set_description(value)

    def initialize(self):
        if self.progress is None:
            display(Markdown(f"### {self.title}")) if self.title is not None else None
            self.progress = tqdm(total=1, desc=self.title, unit=self.unit)
        

    def _new_function(self, current: int, total: int, stop: bool, value: Any) -> bool:
        
        if self.update_every is None:
            self.update_every = max(1, total // 100)  # Update every 1% of Total
        self.initialize()
        
        assert isinstance(self.progress, tqdm), "Progress bar is not initialized."
        assert self.update_every is not None, "Failure in update_every initialization (try setting it manually)."

        if self.progress.total != total:
            self.progress.reset(total=total)

        if (current % self.update_every) == 0 or (current == total) or stop:
            self.progress.n = current
            self.progress.refresh()
            if ((current == total) or stop) and self.close_on_complete:
                self.progress.close()
                self.progress = None
            elif ((current == total) or stop) and not self.close_on_complete:
                self.progress.reset(total=total)
        return False

class NoCallback(Callback):
    """A callback that does nothing."""
    def function(self, current: int, total: int, stop: bool, value: Any) -> bool:
        return False