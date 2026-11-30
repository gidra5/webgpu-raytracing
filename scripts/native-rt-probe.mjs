import { spawnSync } from 'node:child_process';
import { access, mkdir, readdir, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

// Research probe: no renderer dependency, downloads, or global toolchain changes.
if (process.platform !== 'win32' || process.arch !== 'x64')
  throw new Error('This DXR capability probe currently supports Windows x64.');

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const output = join(root, '.cache', 'native-rt-probe');
await mkdir(output, { recursive: true });

const vswhere = join(
  process.env['ProgramFiles(x86)'] ?? 'C:\\Program Files (x86)',
  'Microsoft Visual Studio',
  'Installer',
  'vswhere.exe'
);
const installation = spawnSync(
  vswhere,
  [
    '-latest',
    '-products',
    '*',
    '-requires',
    'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
    '-property',
    'installationPath',
  ],
  { encoding: 'utf8', windowsHide: true }
);
if (
  installation.error ||
  installation.status !== 0 ||
  !installation.stdout.trim()
)
  throw new Error(
    'Install Visual Studio C++ Build Tools and a Windows SDK to run this probe.'
  );

// Any cached headers/library exposing Node-API 8 can be used with compatible
// Node runtimes: the probe does not link against version-specific V8 APIs.
const cache = join(process.env.LOCALAPPDATA, 'node-gyp', 'Cache');
const cachedVersions = await readdir(cache).catch((error) => {
  if (error.code === 'ENOENT') return [];
  throw error;
});
const versions = cachedVersions.sort((a, b) =>
  b.localeCompare(a, undefined, { numeric: true })
);
let headers;
for (const version of versions) {
  const candidate = join(cache, version);
  try {
    await access(join(candidate, 'include', 'node', 'node_api.h'));
    await access(join(candidate, 'x64', 'node.lib'));
    headers = candidate;
    break;
  } catch {
    // A cache entry may be incomplete or contain another architecture only.
  }
}
if (!headers)
  throw new Error(
    'No cached Node development headers and x64 node.lib found. Install headers with node-gyp first.'
  );

const quote = (path) => {
  if (/["%\r\n]/.test(path))
    throw new Error('Unsupported characters in build path.');
  return '"' + path + '"';
};
const batch = join(output, 'build.cmd');
const library = join(output, 'native-rt-probe.node');
await writeFile(
  batch,
  [
    '@echo off',
    'setlocal DisableDelayedExpansion',
    `call ${quote(join(installation.stdout.trim(), 'Common7', 'Tools', 'VsDevCmd.bat'))} -no_logo -arch=x64 -host_arch=x64`,
    'if errorlevel 1 exit /b 1',
    `cl /nologo /std:c++17 /EHsc /MD /LD /DNAPI_VERSION=8 /I${quote(join(headers, 'include', 'node'))} ${quote(join(root, 'research', 'native-desktop', 'probe.cpp'))} /Fonative-rt-probe.obj /link /OUT:${quote(library)} ${quote(join(headers, 'x64', 'node.lib'))} d3d12.lib dxgi.lib`,
    'exit /b %ERRORLEVEL%',
    '',
  ].join('\r\n')
);
const build = spawnSync(
  process.env.ComSpec ?? 'cmd.exe',
  ['/d', '/s', '/c', `"${quote(batch)}"`],
  {
    cwd: output,
    windowsHide: true,
    windowsVerbatimArguments: true,
    encoding: 'utf8',
  }
);
if (build.error || build.status !== 0)
  throw new Error(
    'Native probe build failed:\n' + (build.stderr ?? '') + (build.stdout ?? '')
  );

const require = createRequire(import.meta.url);
const result = {
  node: process.version,
  napi: process.versions.napi,
  headerVersion: headers.split(/[\\/]/).at(-1),
  ...require(library).probe(),
};
await writeFile(
  join(output, 'capabilities.json'),
  JSON.stringify(result, null, 2) + '\n'
);
console.log(JSON.stringify(result, null, 2));
if (!result.adapters.some((adapter) => adapter.supportsHardwareRT))
  process.exitCode = 2;
