# wuwa_cli — the Unreal Engine archive reader

A small .NET 10 program that reads the encrypted archives of Wuthering Waves and Silver Palace with
[CUE4Parse](https://github.com/FabianFG/CUE4Parse). Polylode runs it (`polylode/wuthering_waves/extract.py`,
`polylode/silver_palace/extract.py`), and the packaged program carries it as `tools/WuwaReader`.

## Usage

```
wuwa.exe [--game wuwa|silver_palace] [--usmap <mappings.usmap>] <install> <keys.json> <output> <mode> [argument]
```

- `<install>` holds `Client/Content` for Wuthering Waves, or `SilverPalace` for Silver Palace.
- `<keys.json>` holds `mainKey` and `dynamicKeys` (`[{guid, key}]`) for your version of the game.
- `--usmap` is for Silver Palace versions whose packages use unversioned properties.

Each mode writes its result into `<output>`:

| Mode | Argument | Writes |
|---|---|---|
| `index` | — | `files.txt`: every file in the archives that could be opened |
| `raw` | part of a path | The matching files, as they are |
| `raw-list` | a text file of paths | Those files, as they are |
| `json` | a package | `package.json`: the package's exports |
| `list-meshes` | a text file of packages | `meshes.json`: the skeletal meshes found and the packages that failed |
| `mesh` | a package | One skeletal mesh with its materials and textures, and `export.json` |
| `metadata` | a scope file | The colour space of each exported texture |
| `blueprints` | a scope file | The blueprints of the models in the scope |
| `anim` | a text file of AnimSequences | `<k>.json` with `<k>.acl` (the ACL bone stream as serialized) or `<k>.bin` (sampled frames; for an additive sequence, its stored deltas) |

Nothing it writes is tracked or shipped: it is your own game data, on your machine.

## Building

You need Git and the .NET 10 SDK on `PATH`. The CI and Release workflows run the same steps.

1. Clone CUE4Parse with its submodules into `tools/wuwa_cli/CUE4Parse`, at commit
   `2a159ad0702120db30fdd85c1219dff78e5204b8`. Do not commit the clone.
2. Run the build script from the repository's root:

   ```powershell
   tools/wuwa_cli/build.ps1 -CUE4Parse tools/wuwa_cli/CUE4Parse -Output tools/WuwaReader
   ```

The script applies the two patches below, builds, copies `Detex.dll` out of CUE4Parse and puts CUE4Parse's licence beside
`wuwa.exe`. `build.py` then copies `tools/WuwaReader` into the packaged program.

| Patch | Why it is needed |
|---|---|
| `cue4parse_wuthering_waves.patch` | The game's material parameter records carry a 4-byte flags field and do not pad scalar parameters to 8 bytes |
| | Animation bone streams are kept as serialized. CUE4Parse decodes the game's ACL codec only through a native library built with CMake; Polylode uses the ACL library that comes with AnimeStudio |
| `cue4parse_silver_palace.patch` | The CBT2 pak footer decoding is limited to CBT2's own pak magic, so the standard paks of 1.0 and later open |
| | An encrypted container without a key raises `InvalidAesKeyException` |
| | The custom `SoftPackageReferences` at the end of `FIoContainerHeader` are skipped |

CUE4Parse downloads its Oodle and zlib-ng libraries on first use, into the folder the reader runs in. Polylode runs it in
`reader_runtime` under `%LOCALAPPDATA%\Polylode\assets_cache\wuthering_waves` or `…\silver_palace`.
