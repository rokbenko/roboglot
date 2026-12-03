"""`python -m roboglot`, the same command as `roboglot`.

`roboglot ui` starts every run it drives this way, as `python -P -m roboglot run ...`: the Roboglot
installed beside the page's own Python, whatever is on the PATH, and never a `roboglot/` folder
that happens to sit in the working directory, which `-P` keeps off the import path. An address with
a password in it comes by the environment, and is put back in its place here first
(`command.withheld`)."""

from roboglot.cli import main
from roboglot.command import take_withheld

if __name__ == "__main__":
    take_withheld()
    main()
