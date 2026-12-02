#!/bin/sh
# Render poster.pptx to PDF with Microsoft PowerPoint (macOS), then to PNG.
cd "$(dirname "$0")"
P="$PWD/poster.pptx"; O="$PWD/poster-preview.pdf"
rm -f "$O"
osascript -e "tell application \"Microsoft PowerPoint\"
open POSIX file \"$P\"
delay 3
save active presentation in POSIX file \"$O\" as save as PDF
close active presentation saving no
end tell"
pdftoppm -png -r 100 -singlefile "$O" poster-preview
