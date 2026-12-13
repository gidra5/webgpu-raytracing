import {
  readFile,
  writeFile,
  mkdir,
  copyFile,
  readdir,
} from 'node:fs/promises';
import { createReadStream, createWriteStream } from 'node:fs';
import { createGunzip } from 'node:zlib';
import { pipeline } from 'node:stream/promises';
import { resolve, join, dirname, basename } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { cache, download, exists, sha256 } from './download.mjs';

const project = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const catalog = JSON.parse(
  await readFile(join(project, 'assets/catalog.json'), 'utf8')
);
const lockPath = join(project, 'assets/sources.lock.json');
const lock = JSON.parse(await readFile(lockPath, 'utf8'));
const [command, ...requested] = process.argv.slice(2);
const profileFlag = requested.indexOf('--profile');
const profile =
  profileFlag >= 0
    ? requested.splice(profileFlag, 2)[1]
    : (process.env.ASSET_PROFILE ?? 'full');
if (!['full', 'preview'].includes(profile))
  throw new Error('Asset profile must be full or preview.');
if (!['fetch', 'prepare', 'compress', 'list'].includes(command))
  throw new Error(
    'Usage: assets.mjs fetch|prepare|compress|list [scene-id ... | all]'
  );
const ids = requested.length ? requested : ['all'];
const scenes = ids.includes('all')
  ? catalog.filter((s) => s.source)
  : catalog.filter((s) => ids.includes(s.id));
if (!ids.includes('all'))
  for (const id of ids)
    if (!catalog.some((s) => s.id === id))
      throw new Error('Unknown scene: ' + id);
if (command === 'list') {
  for (const s of catalog) console.log(s.id.padEnd(22), s.name);
  process.exit(0);
}

async function sourceFile(sourceId) {
  const source = lock.sources[sourceId];
  if (!source) throw new Error('Missing source lock: ' + sourceId);
  if (source.kind === 'archive') {
    const candidates = [
      process.env.ORCA_ASSETS_DIR &&
        join(process.env.ORCA_ASSETS_DIR, source.filename),
      source.localName &&
        join(
          'E:/Projects/2026-dissertation/build/orca-downloads',
          source.localName
        ),
      join(cache, 'downloads', source.filename),
    ].filter(Boolean);
    for (const path of candidates)
      if (await exists(path)) {
        const hash = await sha256(path);
        if (hash !== source.sha256)
          throw new Error('Checksum mismatch: ' + path);
        return path;
      }
    const path = candidates[candidates.length - 1];
    await download(source.url, path, source.sha256);
    return path;
  }
  const directory = join(cache, 'sources', sourceId);
  for (const file of source.files)
    await download(file.url, join(directory, file.path), file.sha256);
  return join(directory, source.entry);
}
function run(executable, args) {
  const result = spawnSync(executable, args, {
    cwd: project,
    stdio: 'inherit',
    windowsHide: true,
  });
  if (result.error) throw result.error;
  if (result.status !== 0)
    throw new Error(
      `${basename(executable)} failed with exit code ${result.status}`
    );
}
async function extract(archive, directory) {
  if (await exists(join(directory, '.complete'))) return;
  await mkdir(directory, { recursive: true });
  if (archive.endsWith('.ply.gz')) {
    await pipeline(
      createReadStream(archive),
      createGunzip(),
      createWriteStream(join(directory, basename(archive, '.gz')))
    );
    await writeFile(join(directory, '.complete'), 'verified gzip extracted\n');
    return;
  }
  const listing = spawnSync('tar', ['-tf', archive], {
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    windowsHide: true,
  });
  if (listing.status !== 0) throw new Error('Cannot read archive: ' + archive);
  for (const entry of listing.stdout.split(/\r?\n/))
    if (entry.split(/[\\/]/).includes('..') || /^(?:\/|[A-Za-z]:)/.test(entry))
      throw new Error('Unsafe archive path: ' + entry);
  run('tar', ['-xf', archive, '-C', directory]);
  await writeFile(join(directory, '.complete'), 'verified archive extracted\n');
}
async function convertDDS(directory) {
  const tool = lock.tools?.texconv;
  if (process.platform !== 'win32')
    throw new Error(
      'ORCA DDS conversion currently requires Windows texconv. Prepare the scene on Windows, then serve the resulting GLB on any platform.'
    );
  const executable = join(cache, 'tools/texconv-may2026.exe');
  await download(tool.url, executable, tool.sha256);
  async function visit(path) {
    const entries = await readdir(path, { withFileTypes: true });
    if (
      entries.some((e) => e.name.toLowerCase().endsWith('.dds')) &&
      !(await exists(join(path, '.png-complete')))
    ) {
      run(executable, [
        '-nologo',
        '-y',
        '-ft',
        'PNG',
        '-f',
        'R8G8B8A8_UNORM',
        '-o',
        path,
        join(path, '*.dds'),
      ]);
      await writeFile(join(path, '.png-complete'), 'converted\n');
    }
    for (const entry of entries)
      if (entry.isDirectory()) await visit(join(path, entry.name));
  }
  await visit(directory);
}
async function blender() {
  if (process.env.BLENDER_PATH) return process.env.BLENDER_PATH;
  const windows = process.platform === 'win32';
  if (!windows && process.platform !== 'linux')
    throw new Error('Set BLENDER_PATH to Blender 4.3.2 on this platform.');
  const filename = windows
    ? 'blender-4.3.2-windows-x64.zip'
    : 'blender-4.3.2-linux-x64.tar.xz';
  const hash = windows
    ? '933a62a770c941e316535f893629ff106ddd2aa5a956f0081ec557439073d4f6'
    : '4da1c956673c0485e63054e563ee69198cc8f80d8157dd7592dffc8a6a5592e6';
  const archive = join(cache, 'tools', filename),
    directory = join(cache, 'tools', 'blender-4.3.2');
  if (!(await exists(join(directory, '.complete')))) {
    await download(
      'https://download.blender.org/release/Blender4.3/' + filename,
      archive,
      hash
    );
    await extract(archive, directory);
  }
  return join(
    directory,
    windows
      ? 'blender-4.3.2-windows-x64/blender.exe'
      : 'blender-4.3.2-linux-x64/blender'
  );
}
const fetched = new Map();
for (const scene of scenes) {
  if (!scene.source) continue;
  if (command === 'compress') {
    const path = join(
      project,
      '.cache/prepared/scenes',
      scene.id,
      profile === 'preview' ? 'preview' : '',
      'scene.glb'
    );
    if (!(await exists(path)))
      throw Error(
        'Prepare the scene before compressing its textures: ' + scene.id
      );
    run(process.execPath, [
      '--import',
      'tsx',
      join(project, 'scripts/compress-textures.ts'),
      path,
    ]);
    continue;
  }
  const source = lock.sources[scene.source];
  const path = fetched.get(scene.source) ?? (await sourceFile(scene.source));
  fetched.set(scene.source, path);
  if (scene.environmentSource === 'bundled') {
    const environment = lock.environments[scene.environment];
    if (
      !environment ||
      (await sha256(join(project, 'assets', scene.environment))) !==
        environment.sha256
    )
      throw new Error(
        'Bundled environment checksum mismatch: ' + scene.environment
      );
  }
  console.log('Verified', scene.id);
  if (command !== 'prepare') continue;
  const sceneDirectory = join(project, '.cache/prepared/scenes', scene.id);
  if (
    profile === 'full' &&
    (await exists(join(sceneDirectory, 'provenance.json')))
  ) {
    const previous = JSON.parse(
      await readFile(join(sceneDirectory, 'provenance.json'), 'utf8')
    );
    if (previous.profile === 'preview') {
      const preview = join(sceneDirectory, 'preview');
      await mkdir(preview, { recursive: true });
      for (const entry of await readdir(sceneDirectory, {
        withFileTypes: true,
      }))
        if (entry.isFile())
          await copyFile(
            join(sceneDirectory, entry.name),
            join(preview, entry.name)
          );
    }
  }
  const output =
    profile === 'preview' ? join(sceneDirectory, 'preview') : sceneDirectory;
  await mkdir(output, { recursive: true });
  let input = path;
  if (source.kind === 'archive') {
    const extracted = join(cache, 'extracted', scene.source);
    await extract(path, extracted);
    if (scene.source === 'bistro' || scene.source === 'emerald')
      await convertDDS(extracted);
    input = join(extracted, scene.entry);
  }
  const needsBlender = source.kind === 'archive' && !/\.glb$/i.test(input);
  if (needsBlender) {
    const converted = join(
      cache,
      'converted',
      scene.id + '-' + profile + '.glb'
    );
    await mkdir(dirname(converted), { recursive: true });
    const conversionStamp = JSON.stringify({
      source: source.sha256,
      entry: scene.entry,
      profile: profile,
      converter: await sha256(join(project, 'scripts/convert_scene.py')),
      blender: '4.3.2',
    });
    const stampPath = converted + '.stamp.json';
    const cachedConversion =
      (await exists(converted)) &&
      (await exists(stampPath)) &&
      (await readFile(stampPath, 'utf8')) === conversionStamp;
    if (!cachedConversion) {
      run(await blender(), [
        '--background',
        '--factory-startup',
        '--python',
        join(project, 'scripts/convert_scene.py'),
        '--',
        input,
        converted,
        scene.id,
        profile,
      ]);
      await writeFile(stampPath, conversionStamp);
    }
    input = converted;
  }
  run(process.execPath, [
    ...process.execArgv.filter((arg) =>
      arg.startsWith('--max-old-space-size=')
    ),
    '--import',
    'tsx',
    join(project, 'scripts/prepare-scene.ts'),
    input,
    join(output, 'scene.glb'),
    scene.name,
    profile,
    scene.source,
  ]);
  for (const file of source.kind === 'gltf'
    ? source.files.filter((f) => /license|readme/i.test(f.path))
    : []) {
    const target = join(output, basename(file.path));
    await copyFile(join(cache, 'sources', scene.source, file.path), target);
  }
  if (source.kind === 'archive') {
    const root = join(cache, 'extracted', scene.source);
    async function copyCredits(directory) {
      for (const entry of await readdir(directory, { withFileTypes: true })) {
        const path = join(directory, entry.name);
        if (entry.isDirectory()) await copyCredits(path);
        else if (
          /^(?:licen[cs]e|readme|copyright|attribution)/i.test(entry.name)
        )
          await copyFile(path, join(output, entry.name));
      }
    }
    await copyCredits(root);
  }
  await writeFile(
    join(output, 'provenance.json'),
    JSON.stringify(
      {
        scene: scene.id,
        source: source.url ?? source.revision,
        credit: source.credit,
        entry: scene.entry,
        sourceChecksum: source.sha256 ?? source.files,
        profile: profile,
        preparedSha256: await sha256(join(output, 'scene.glb')),
        blender: needsBlender ? '4.3.2' : undefined,
      },
      null,
      2
    )
  );
  if (scene.environment) {
    const environment =
      scene.environmentSource === 'bundled'
        ? join(project, 'assets', scene.environment)
        : join(
            cache,
            'extracted',
            scene.source,
            dirname(scene.entry),
            scene.environment
          );
    await copyFile(
      environment,
      join(
        output,
        scene.environment.endsWith('.exr')
          ? 'environment.exr'
          : 'environment.hdr'
      )
    );
    await writeFile(
      join(output, 'environment.sha256'),
      await sha256(environment)
    );
    await writeFile(
      join(output, 'environment.attribution.json'),
      JSON.stringify(
        scene.environmentSource === 'bundled'
          ? lock.environments[scene.environment]
          : {
              environment: scene.environment,
              source: source.url,
              credit:
                source.environmentCredit ??
                'See the included ORCA source credits and license.',
            },
        null,
        2
      )
    );
  }
  if (process.platform === 'win32')
    run(process.execPath, [
      '--import',
      'tsx',
      join(project, 'scripts/compress-textures.ts'),
      join(output, 'scene.glb'),
    ]);
  console.log('Prepared', scene.id);
}
if (command === 'prepare') {
  await mkdir(join(project, '.cache/prepared/scenes'), { recursive: true });
  const available = [];
  for (const scene of catalog) {
    const directory = join(project, '.cache/prepared/scenes', scene.id);
    if (
      !scene.source ||
      (await exists(join(directory, 'scene.glb'))) ||
      (await exists(join(directory, 'preview/scene.glb')))
    )
      available.push(scene.id);
  }
  await writeFile(
    join(project, '.cache/prepared/scenes/available.json'),
    JSON.stringify(available)
  );
}
