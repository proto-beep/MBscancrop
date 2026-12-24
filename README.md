# MBscancrop

Crop, straighten and name scans of music releases for [MusicBrainz](https://musicbrainz.org). A Windows program, plus a userscript for the upload.

> Created with AI: written by Claude (Anthropic). Check the images before you upload them.

## Features

- Finds CDs, booklets, sleeves and cassettes on a scan, crops and straightens them
- Names the images by [cover art type](https://musicbrainz.org/doc/Cover_Art/Types), in a folder named after the release
- Everything can be corrected by hand, with undo
- Redacts dedications or numbers for good
- Suggests standard formats from the measured size
- Scanner profiles from a colour chart (IT8, ColorChecker and others) or by hand, for true colours
- Never changes your originals; keeps format, resolution and colour profile

## Install

1. **Code → Download ZIP**, then unpack it.
2. Double-click `Start.bat`. The first start downloads about 200 MB, which takes a few minutes. Windows may warn about an unknown publisher; choose **Run**.

## Use

1. Drag scans or a folder into the window, or onto `Start.bat`.
2. Check the crops and tick the types.
3. Paste the MusicBrainz link under **Release & folder**.
4. **Save all**.

Keys and details: [Read me.txt](Read%20me.txt)

## Userscript

Fills in types and comments on MusicBrainz's **Add cover art** page from the file names, e.g. `02 Front, Back, Spine (disc 1).jpg`. It never submits anything.

[Install the userscript](https://raw.githubusercontent.com/proto-beep/MBscancrop/main/userscript/cover-art-types-from-filenames.user.js) (needs [Violentmonkey](https://violentmonkey.github.io/) or [Tampermonkey](https://www.tampermonkey.net/))

## Good to know

MusicBrainz does not want edited or "improved" artwork, nor square versions of artwork that is not square. Use the colour and ratio tools with care.

## License

[CC0 1.0](LICENSE). The ColorChecker values in `program/charts.json` were published by X-Rite and taken from [colour-science](https://github.com/colour-science/colour).
