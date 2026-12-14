# wuwa_cli — the Unreal Engine game-file reader (Wuthering Waves & Silver Palace)

Polylode reads Wuthering Waves and Silver Palace installs through this small .NET 10 program (`polylode/wuthering_waves/extract.py` and `polylode/silver_palace/extract.py` run it), which the packaged program carries as `tools/WuwaReader`. It mounts `<install>/Client/Content` (Wuthering Waves) or `<install>/SilverPalace` (Silver Palace, with `--game silver_palace` and optional `--usmap <mappings.usmap>`) with your AES keys file and writes what a mode asks for under an output folder:

    wuwa.exe [--game wuwa|silver_palace] [--usmap mappings.usmap] <install> <keys.json> <output> index
    wuwa.exe ... raw-list <list.txt>   # copy those archive files out as they are
    wuwa.exe ... json <package>        # one package's exports as JSON
    wuwa.exe ... blueprints <scope.json>
    wuwa.exe ... mesh <package>        # one skeletal mesh, its materials and textures
    wuwa.exe ... metadata <scope.json> # each exported texture's colour space
    wuwa.exe ... anim <list.txt>       # each listed AnimSequence: <k>.json with <k>.acl
                                       # (its ACL bone stream as serialized) or <k>.bin
                                       # (sampled frames; an additive sequence's stored deltas)

`<keys.json>` holds `mainKey` and `dynamicKeys` (`[{guid, key}]`) for your client version.

## Building

The CI and Release workflows build it on every push (`.github/workflows`); to build it yourself:

1. Clone [CUE4Parse](https://github.com/FabianFG/CUE4Parse) at commit
   `2a159ad0702120db30fdd85c1219dff78e5204b8` into `tools/wuwa_cli/CUE4Parse`, with its submodules.
2. `tools/wuwa_cli/build.ps1 -CUE4Parse tools/wuwa_cli/CUE4Parse -Output tools/WuwaReader` (the .NET 10 SDK
   on `PATH`). It applies `cue4parse_wuthering_waves.patch` (this game's material parameter records carry a
   4-byte flags field and do not pad scalar parameters to 8 bytes; and an animation's bone stream is kept as
   serialized, for this game's ACL codec, which CUE4Parse decodes only through its CMake-built native library —
   Polylode decodes it with the ACL library AnimeStudio carries) and `cue4parse_silver_palace.patch` (limits the
   CBT2 pak footer XOR to CBT2's custom pak magic so 1.0+ standard-magic paks mount cleanly, and raises
   `InvalidAesKeyException` when no key is supplied for an encrypted container), builds, copies `Detex.dll` out of
   CUE4Parse and puts its licence beside `wuwa.exe`; `build.py` copies that folder into the program.

CUE4Parse fetches its Oodle and zlib-ng libraries on first use, into the folder the reader runs in
(Polylode runs it in `%LOCALAPPDATA%\Polylode\assets_cache\wuthering_waves\reader_runtime`).

Nothing it writes is tracked or shipped: it is your own game data, on your machine.
