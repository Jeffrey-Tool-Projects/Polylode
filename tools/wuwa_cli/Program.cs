using CUE4Parse.Compression;
using CUE4Parse.Encryption.Aes;
using CUE4Parse.FileProvider;
using CUE4Parse.MappingsProvider.Usmap;
using CUE4Parse.UE4.Objects.Core.Misc;
using CUE4Parse.UE4.Versions;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using CUE4Parse.UE4.Assets.Exports.Engine;
using CUE4Parse_Conversion;
using CUE4Parse_Conversion.Animations;
using CUE4Parse_Conversion.Options;
using CUE4Parse_Conversion.Writers.ActorX.Structs.Animations;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Assets.Exports.Animation;
using CUE4Parse.UE4.Assets.Exports.Material;
using Serilog;
using CUE4Parse.UE4.Assets.Exports.Texture;
using CUE4Parse.UE4.VirtualFileSystem;
using System.Security.Cryptography;

Log.Logger = new LoggerConfiguration().MinimumLevel.Warning().WriteTo.Console().CreateLogger();
CUE4Parse.CUE4ParseLog.UseLogger(Log.Logger);

var gameId = "wuwa";
string? usmapPath = null;
var positional = new List<string>();
for (var i = 0; i < args.Length; i++)
{
    if (args[i] == "--game" && i + 1 < args.Length) { gameId = args[++i].ToLowerInvariant(); continue; }
    if (args[i] == "--usmap" && i + 1 < args.Length) { usmapPath = args[++i]; continue; }
    positional.Add(args[i]);
}
args = positional.ToArray();
if (args.Length < 4) throw new ArgumentException("[--game wuwa|silver_palace] [--usmap mappings.usmap] gameRoot keysFile outputDir mode [path]");
var (gameEnum, gameName, contentSubdir) = gameId switch
{
    "wuwa" or "wuthering_waves" => (EGame.GAME_WutheringWaves, "WutheringWaves", "Client/Content"),
    "silver_palace" or "silverpalace" => (EGame.GAME_SilverPalace, "SilverPalace", "SilverPalace"),
    _ => throw new ArgumentException($"Unknown game: {gameId}")
};
var output = Path.GetFullPath(args[2]);
Directory.CreateDirectory(output);
using var provider = new DefaultFileProvider(Path.Combine(args[0], contentSubdir),
    SearchOption.AllDirectories, new VersionContainer(gameEnum),
    StringComparer.OrdinalIgnoreCase);
var silverCustomEncryption = gameEnum == EGame.GAME_SilverPalace ? provider.CustomEncryption : null;
if (silverCustomEncryption != null)
    provider.CustomEncryption = null;
if (!string.IsNullOrWhiteSpace(usmapPath))
    provider.MappingsContainer = new FileUsmapTypeMappingsProvider(usmapPath);
provider.Initialize();
provider.Mount();
var keys = JObject.Parse(File.ReadAllText(args[1]));
var submitted = new Dictionary<FGuid, FAesKey>();
var mainKeyHex = keys.Value<string>("mainKey");
FAesKey? mainKey = null;
if (!string.IsNullOrWhiteSpace(mainKeyHex))
{
    mainKey = new FAesKey(mainKeyHex);
    submitted[new FGuid()] = mainKey;
}
foreach (var key in keys["dynamicKeys"] ?? new JArray())
    submitted[new FGuid(key.Value<string>("guid")!.Replace("-", ""))] = new FAesKey(key.Value<string>("key")!);
if (gameEnum == EGame.GAME_SilverPalace && mainKey != null && mainKey.Key.Any(b => b != 0))
{
    foreach (var guid in provider.RequiredKeys)
        submitted.TryAdd(guid, mainKey);
}
if (submitted.Count > 0)
    provider.SubmitKeys(submitted);
if (silverCustomEncryption != null && submitted.Count > 0 && provider.UnloadedVfs.Count > 0)
{
    provider.CustomEncryption = silverCustomEncryption;
    foreach (var reader in provider.UnloadedVfs)
        if (reader.IsEncrypted)
            reader.CustomEncryption = silverCustomEncryption;
    provider.SubmitKeys(submitted);
    if (mainKey != null && mainKey.Key.Any(b => b != 0) && provider.UnloadedVfs.Count > 0)
    {
        var fallback = new Dictionary<FGuid, FAesKey>();
        foreach (var guid in provider.RequiredKeys)
            fallback[guid] = mainKey;
        if (fallback.Count > 0)
            provider.SubmitKeys(fallback);
    }
}
Console.WriteLine($"Mounted={provider.MountedVfs.Count} Unmounted={provider.UnloadedVfs.Count} Files={provider.Files.Count}");
var report = new
{
    game = gameName, parserVersion = typeof(DefaultFileProvider).Assembly.FullName,
    usmap = string.IsNullOrWhiteSpace(usmapPath) ? null : Path.GetFullPath(usmapPath),
    mounted = provider.MountedVfs.Select(v => new { v.Path, count = v.Files.Count }).OrderBy(v => v.Path),
    unmounted = provider.UnloadedVfs.Select(v => new { v.Path, guid = v.EncryptionKeyGuid.ToString() }).OrderBy(v => v.Path)
};
File.WriteAllText(Path.Combine(output, "mount.json"), JsonConvert.SerializeObject(report, Formatting.Indented));
if (args[3] == "index")
{
    File.WriteAllLines(Path.Combine(output, "files.txt"), provider.Files.Keys.Order());
    return;
}
if (args.Length < 5) throw new ArgumentException("path is required");
OodleHelper.Initialize();
ZlibHelper.Initialize();
var detex = Path.Combine(AppContext.BaseDirectory, "Detex.dll");
CUE4Parse_Conversion.Textures.BC.DetexHelper.LoadDll(detex);
CUE4Parse_Conversion.Textures.BC.DetexHelper.Initialize(detex);
if (args[3] is "raw" or "raw-list")
{
    var paths = args[3] == "raw-list" ? File.ReadAllLines(args[4]).ToHashSet(StringComparer.OrdinalIgnoreCase) : null;
    foreach (var file in provider.Files.Values.Where(f => paths != null ? paths.Contains(f.Path) : f.Path.Contains(args[4], StringComparison.OrdinalIgnoreCase)))
    {
        var destination = Path.GetFullPath(Path.Combine(output, file.Path));
        if (!destination.StartsWith(output + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Archive path escaped output");
        Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
        File.WriteAllBytes(destination, file.Read());
        Console.WriteLine(file.Path);
    }
    return;
}
if (args[3] == "json")
{
    var package = provider.LoadPackage(args[4]);
    File.WriteAllText(Path.Combine(output, "package.json"), JsonConvert.SerializeObject(package.GetExports(), Formatting.Indented));
    return;
}
if (args[3] == "blueprints")
{
    var scope = JObject.Parse(File.ReadAllText(args[4]));
    var modelIds = scope["models"]!.SelectMany(model => model["owners"]!)
        .Select(owner => owner.Value<int>("model_id")).Distinct();
    var pending = new Queue<string>();
    foreach (var id in modelIds)
    {
        var preload = scope["preloads"]![id.ToString()]!;
        foreach (var path in preload["actorclass"]!.Values<string>().Append(preload.Value<string>("actorclasspath")))
            if (!string.IsNullOrWhiteSpace(path) && path != "None") pending.Enqueue(path!.Split('.')[0]);
    }
    var visited = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
    var records = new List<object>();
    while (pending.TryDequeue(out var path))
    {
        path = provider.FixPath(path).Replace(".uasset", "");
        if (!visited.Add(path)) continue;
        if (!provider.TryGetGameFile(path + ".uasset", out var file)) continue;
        var objects = JArray.Parse(JsonConvert.SerializeObject(provider.LoadPackage(path).GetExports()));
        var name = Path.GetFileName(path) + "_" + Convert.ToHexStringLower(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(path)))[..8] + ".json";
        var jsonPath = Path.Combine(output, name);
        File.WriteAllText(jsonPath, objects.ToString(Formatting.Indented));
        var parents = objects.Where(item => item.Value<string>("Type")?.EndsWith("GeneratedClass") == true)
            .Select(item => item["SuperStruct"]?.Value<string>("ObjectPath")).Where(value => value != null)
            .Select(value => value!.Split('.')[0]).ToArray();
        foreach (var parent in parents) pending.Enqueue(parent);
        records.Add(new { package = path, json_file = jsonPath, parents,
            sha256 = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(jsonPath))) });
        Console.WriteLine($"BLUEPRINT_PARSED {path}");
    }
    File.WriteAllText(Path.Combine(output, "blueprint_index.json"), JsonConvert.SerializeObject(records, Formatting.Indented));
    return;
}
if (args[3] == "metadata")
{
    var scope = JObject.Parse(File.ReadAllText(args[4]));
    foreach (var entry in scope["models"]!)
    {
        var ident = entry.Value<string>("ident")!;
        var directory = Path.Combine(output, ident);
        var exportPath = Path.Combine(directory, "export.json");
        if (!File.Exists(exportPath)) continue;
        var exports = JArray.Parse(File.ReadAllText(exportPath));
        if (exports.Any(item => !item.Value<bool>("Success"))) continue;
        var mesh = provider.LoadPackage(entry.Value<string>("package")!).GetExports().OfType<USkinnedAsset>().First();
        if (!File.Exists(Path.Combine(directory, "texture_metadata.json")))
            MeshDump.Write(mesh, directory);
        var records = new List<object>();
        foreach (var item in exports)
        {
            var objectPath = item.Value<string>("ObjectPath")!;
            var files = item["DiskFilePaths"]!.Values<string>().ToArray();
            if (!files.Any(path => new[] { ".png", ".hdr", ".dds", ".exr" }
                    .Any(extension => path!.EndsWith(extension, StringComparison.OrdinalIgnoreCase)))) continue;
            var texture = provider.LoadPackageObject<UTexture>(objectPath);
            records.Add(new { source = objectPath, texture.SRGB, normal_map = texture.IsNormalMap,
                compression = texture.CompressionSettings.ToString(), format = texture.Format.ToString(), files });
        }
        File.WriteAllText(Path.Combine(directory, "texture_metadata.json"), JsonConvert.SerializeObject(records, Formatting.Indented));
        var packages = exports.Select(item => item.Value<string>("ObjectPath")!.Split('.')[0])
            .Append(entry.Value<string>("package")!.Replace(".uasset", "")).Distinct();
        var sources = new List<object>();
        foreach (var package in packages)
        foreach (var extension in new[] { ".uasset", ".uexp", ".ubulk", ".uptnl" })
        {
            if (!provider.TryGetGameFile(package + extension, out var file)) continue;
            sources.Add(new { file.Path, file.Size, archive = (file as VfsEntry)?.Vfs.Path,
                sha256 = Convert.ToHexStringLower(SHA256.HashData(file.Read())) });
        }
        File.WriteAllText(Path.Combine(directory, "source_provenance.json"), JsonConvert.SerializeObject(sources, Formatting.Indented));
        Console.WriteLine($"METADATA_COMPLETED {ident} textures={records.Count}");
        GC.Collect();
    }
    return;
}
if (args[3] == "anim")
{
    // each AnimSequence package listed in args[4] as its skeleton bones' local transforms on every frame, sampled
    // by CUE4Parse's own decoder (ConvertAnims, CAnimTrack.GetBoneTransform), in Unreal's space and units:
    // <k>.json (the sequence, its skeleton, rate, frames, bone names, which bones have keys) and <k>.bin
    // (float32 frames × bones × [qx qy qz qw px py pz sx sy sz]); a bone without keys holds the skeleton's ref pose,
    // in an additive sequence the additive identity (its frames are the stored deltas); the .json carries the
    // reference pose and which components each bone's track keys
    var listed = File.ReadAllLines(args[4]).Where(line => line.Trim().Length > 0).ToArray();
    for (var k = 0; k < listed.Length; k++)
    {
        var package = listed[k].Trim();
        var sequence = provider.LoadPackage(package).GetExports().OfType<UAnimSequence>().FirstOrDefault();
        if (sequence == null) { Console.WriteLine($"ANIM_SKIPPED {package} no AnimSequence"); continue; }
        var skeleton = sequence.Skeleton.Load<USkeleton>();
        if (skeleton == null) { Console.WriteLine($"ANIM_SKIPPED {package} no skeleton"); continue; }
        var reference = skeleton.ReferenceSkeleton;
        var count = reference.FinalRefBoneInfo.Length;
        var floatCurves = sequence.CompressedCurveData?.FloatCurves ?? sequence.RawCurveData?.FloatCurves;
        var curveNames = floatCurves?.Select(curve => curve.CurveName.Text).ToArray()
                         ?? sequence.CompressedCurveNames?.Select(curve => curve.DisplayName.Text).ToArray() ?? [];
        var curveFrames = Math.Max(sequence.NumFrames, 1);
        var curveRate = sequence.SequenceLength > 0 ? (curveFrames - 1) / sequence.SequenceLength : 30f;
        var curveValues = floatCurves?.Select(curve => Enumerable.Range(0, curveFrames)
            .Select(frame => curve.FloatCurve.Eval(curveRate > 0 ? frame / curveRate : 0)).ToArray()).ToArray();
        if (floatCurves == null && sequence.CompressedCurveByteStream is { Length: > 0 } curveStream)
            File.WriteAllBytes(Path.Combine(output, $"{k}.curves.acl"), curveStream);
        else
            File.Delete(Path.Combine(output, $"{k}.curves.acl"));
        var curves = new { names = curveNames, rate = curveRate, values = curveValues,
                           codec = sequence.CurveCodecPath };
        if (sequence.CompressedDataStructure == null && sequence.SerializedBoneByteStream is { Length: > 0 } stream)
        {
            // a codec this parser cannot decode (the game's ACL one): its buffer as serialized, which track drives
            // which skeleton bone, and the skeleton's ref pose for the bones no track drives; decoded by the caller
            File.WriteAllBytes(Path.Combine(output, $"{k}.acl"), stream);
            File.WriteAllText(Path.Combine(output, $"{k}.json"), JsonConvert.SerializeObject(new
            {
                package, name = sequence.Name, skeleton = skeleton.GetPathName(), codec = sequence.BoneCodecDDCHandle,
                frames = sequence.NumFrames, length = sequence.SequenceLength, rate_scale = sequence.RateScale, curves,
                additive = sequence.AdditiveAnimType != EAdditiveAnimationType.AAT_None,
                bones = reference.FinalRefBoneInfo.Select(info => info.Name.Text),
                tracks = sequence.CompressedTrackToSkeletonMapTable.Select(map => map.BoneTreeIndex),
                reference = reference.FinalRefBonePose.Select(rest => new[] { rest.Rotation.X, rest.Rotation.Y,
                    rest.Rotation.Z, rest.Rotation.W, rest.Translation.X, rest.Translation.Y, rest.Translation.Z,
                    rest.Scale3D.X, rest.Scale3D.Y, rest.Scale3D.Z })
            }, Formatting.Indented));
            Console.WriteLine($"ANIM_RAW {package} codec={sequence.BoneCodecDDCHandle} bytes={stream.Length}");
            continue;
        }
        // an additive sequence as it is stored, its deltas: ConvertAnims lays an additive sequence on its base pose
        // (AnimConverter.ConvertAdditive) and gives every bone a full track, so its frames were base + delta on every
        // bone and neither the delta nor which bones it keys could be read back (IslandLife §7.1789, Fuluoluo Md1's
        // Rib_Stand1). With the type cleared for the conversion the tracks stay the stored ones; a component a track
        // has no keys for is the additive identity (rotation identity, move 0, scale 0: the engine lays scale as
        // base × (1 + s), FTransform.AccumulateWithAdditiveScale), as FAnimationRuntime.LoadAsPoses reads one
        var additiveType = sequence.AdditiveAnimType;
        var additive = additiveType != EAdditiveAnimationType.AAT_None;
        CAnimSequence converted;
        sequence.AdditiveAnimType = EAdditiveAnimationType.AAT_None;
        try { converted = skeleton.ConvertAnims(sequence).Sequences[0]; }
        finally { sequence.AdditiveAnimType = additiveType; }
        if (additive && sequence.CompressedDataStructure is FUECompressedAnimData
            { KeyEncodingFormat: AnimationKeyFormat.AKF_PerTrackCompression } perTrack)
        {
            // the per-track reader gives a component the track does not store one key of the full pose's identity
            // (AnimConverter.ReadPerTrackData: move 0, rotation identity, scale 1); in an additive sequence that
            // scale is a delta of 1, twice the size (Fuluoluo Md1's Rib_Stand1 stores no scale): such a component
            // is left without keys, the additive identity
            for (var bone = 0; bone < count && bone < converted.Tracks.Count; bone++)
            {
                var track = sequence.FindTrackForBoneIndex(bone);
                if (track < 0) continue;
                var stored = converted.Tracks[bone];
                if (perTrack.CompressedTrackOffsets[track * 2] == -1) stored.KeyPos = [];
                if (perTrack.CompressedTrackOffsets[track * 2 + 1] == -1) stored.KeyQuat = [];
                if (!perTrack.CompressedScaleOffsets.IsValid() || perTrack.CompressedScaleOffsets.OffsetData[track] == -1)
                    stored.KeyScale = [];
            }
        }
        var frames = Math.Max(converted.NumFrames, 1);
        using (var bin = new BinaryWriter(File.Create(Path.Combine(output, $"{k}.bin"))))
            for (var frame = 0; frame < frames; frame++)
            for (var bone = 0; bone < count; bone++)
            {
                var rest = reference.FinalRefBonePose[bone];
                var quat = additive ? FQuat.Identity : rest.Rotation;
                var position = additive ? FVector.ZeroVector : rest.Translation;
                var scale = additive ? FVector.ZeroVector : rest.Scale3D;
                if (bone < converted.Tracks.Count)
                    converted.Tracks[bone].GetBoneTransform(frame, frames, ref quat, ref position, ref scale);
                foreach (var value in new[] { quat.X, quat.Y, quat.Z, quat.W, position.X, position.Y, position.Z,
                             scale.X, scale.Y, scale.Z })
                    bin.Write(value);
            }
        File.WriteAllText(Path.Combine(output, $"{k}.json"), JsonConvert.SerializeObject(new
        {
            package, name = sequence.Name, skeleton = skeleton.GetPathName(), rate = converted.FramesPerSecond,
            frames, additive, additive_type = additiveType.ToString(), base_pose = sequence.RefPoseType.ToString(),
            key_format = (sequence.CompressedDataStructure as FUECompressedAnimData)?.KeyEncodingFormat.ToString(),
            curves, rate_scale = MathF.Max(1, sequence.RateScale),
            bones = reference.FinalRefBoneInfo.Select(info => info.Name.Text),
            keyed = Enumerable.Range(0, count).Select(bone => bone < converted.Tracks.Count && converted.Tracks[bone].HasKeys()),
            // per bone, whether its track keys the rotation, the move, the scale (a component without keys holds
            // the reference pose's, in an additive sequence the additive identity)
            components = Enumerable.Range(0, count).Select(bone => bone < converted.Tracks.Count
                ? new[] { converted.Tracks[bone].KeyQuat.Length > 0, converted.Tracks[bone].KeyPos.Length > 0,
                          converted.Tracks[bone].KeyScale.Length > 0 }
                : new[] { false, false, false }),
            reference = reference.FinalRefBonePose.Select(rest => new[] { rest.Rotation.X, rest.Rotation.Y,
                rest.Rotation.Z, rest.Rotation.W, rest.Translation.X, rest.Translation.Y, rest.Translation.Z,
                rest.Scale3D.X, rest.Scale3D.Y, rest.Scale3D.Z })
        }, Formatting.Indented));
        Console.WriteLine($"ANIM_WRITTEN {package} frames={frames} bones={count}");
    }
    return;
}
if (args[3] == "list-meshes")
{
    var listed = File.ReadAllLines(args[4]).Where(line => line.Trim().Length > 0).ToArray();
    var found = new List<object>();
    var errors = new List<object>();
    foreach (var raw in listed)
    {
        var package = raw.Trim();
        try
        {
            var meshes = provider.LoadPackage(package).GetExports().OfType<USkinnedAsset>().ToArray();
            foreach (var mesh in meshes)
            {
                var bones = mesh.ReferenceSkeleton?.FinalRefBoneInfo?.Length ?? 0;
                found.Add(new { package, name = mesh.Name, bones });
            }
        }
        catch (Exception ex)
        {
            errors.Add(new { package, error = ex.Message });
        }
    }
    File.WriteAllText(Path.Combine(output, "meshes.json"),
        JsonConvert.SerializeObject(new { meshes = found, errors }, Formatting.Indented));
    Console.WriteLine($"LIST_MESHES count={found.Count} errors={errors.Count}");
    return;
}
if (args[3] == "mesh")
{
    var objects = provider.LoadPackage(args[4]).GetExports().ToArray();
    var meshes = objects.OfType<USkinnedAsset>().ToArray();
    if (meshes.Length == 0) throw new InvalidDataException("No skeletal mesh in package");
    var session = new ExportSession { MaxDegreeOfParallelism = 1 };
    foreach (var mesh in meshes)
    {
        MeshDump.Write(mesh, output);
        session.Add(mesh);
    }
    var results = await session.RunAsync(output, new ExportOptions(materialDepth: EMaterialDepth.AllLayers));
    File.WriteAllText(Path.Combine(output, "export.json"), JsonConvert.SerializeObject(results, Formatting.Indented));
    if (results.Any(result => !result.Success)) throw new InvalidDataException("Export contains failed dependencies");
    return;
}
throw new ArgumentException("Unknown mode");
