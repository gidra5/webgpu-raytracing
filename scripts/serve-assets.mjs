import { createServer } from 'node:http';
import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { resolve, sep, extname } from 'node:path';

export function assetMiddleware(root = resolve('.cache/prepared/scenes')) {
  return async (req, res) => {
    const path = decodeURIComponent(
      new URL(req.url, 'http://localhost').pathname
    ).replace(/^.*?\/assets\/scenes\//, '');
    const defaultEnvironment = new URL(
      req.url,
      'http://localhost'
    ).pathname.endsWith('/assets/environments/reference.exr');
    const file = defaultEnvironment
      ? resolve('assets/qwantani_afternoon_puresky_4k.exr')
      : resolve(root, path);
    if (!defaultEnvironment && !file.startsWith(root + sep)) {
      res.writeHead(403);
      res.end();
      return;
    }
    res.setHeader('Access-Control-Allow-Origin', '*');
    try {
      const info = await stat(file);
      if (!info.isFile()) throw new Error('not a file');
      res.setHeader(
        'Content-Type',
        extname(file) === '.glb'
          ? 'model/gltf-binary'
          : extname(file) === '.json'
            ? 'application/json'
            : 'text/plain'
      );
      res.setHeader('Content-Length', info.size);
      res.setHeader('Cache-Control', 'no-cache');
      if (req.method === 'HEAD') res.end();
      else createReadStream(file).pipe(res);
    } catch {
      if (path === 'available.json') {
        res.setHeader('Content-Type', 'application/json');
        res.end('["reference"]');
      } else {
        res.writeHead(404);
        res.end('Prepare this scene with npm run assets:prepare -- <scene-id>');
      }
    }
  };
}
if (process.argv[1]?.endsWith('serve-assets.mjs'))
  createServer(assetMiddleware()).listen(3001, '127.0.0.1', () =>
    console.log('Scene assets: http://127.0.0.1:3001/assets/scenes/')
  );
