"""Launch the mouth timing viewer."""

from shared.config import viewerArguments
from viewer.playback import showRandomSamples


if __name__ == "__main__":
    args = viewerArguments()
    showRandomSamples(10, category=args.category, pilot=args.pilot,
                      pilotFile=args.pilot_file, comparePilotFile=args.compare_pilot_file)
