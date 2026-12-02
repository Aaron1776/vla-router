#!/bin/sh
# Render poster-v2.pptx to PDF with Microsoft PowerPoint (macOS), then to PNG.
# PowerPoint can serve a cached copy of a path it opened before, so export from
# a uniquely named temporary copy.
cd "$(dirname "$0")"
T="$PWD/.render-$$-poster-v2.pptx"; O="$PWD/poster-v2-preview.pdf"
cp poster-v2.pptx "$T"; rm -f "$O"
osascript -e "tell application \"Microsoft PowerPoint\"
open POSIX file \"$T\"
delay 3
save active presentation in POSIX file \"$O\" as save as PDF
close active presentation saving no
end tell"
rm -f "$T"
pdftoppm -png -r 100 -singlefile "$O" poster-v2-preview
