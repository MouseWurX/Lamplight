#!/usr/bin/env node
// Unsigned-file check for the Windows download (from Bob's installer/check-signed.js and src/app-control.js, so the
// check stays with the engine now that Lamplight builds it). Lists every Windows program file (exe, dll, node, sys,
// pyd) without a signature in the folders given: Windows' Smart App Control stops unsigned files it hasn't seen before.
//
//   node lamplight/ci/check-signed.mjs <folder> [<folder>...] [--require] [--summary <file>]
//
// It reports and exits 0, unless --require is given: then any unsigned file fails the check. CI passes --require only
// once the repository variable REQUIRE_SIGNED is "true" (after signing is set up), so until then a build is never
// stopped by it. --summary appends the list as Markdown (for GitHub's job summary). It reads headers, it runs nothing.
import fs from 'node:fs';
import path from 'node:path';

// Does a Windows program file (exe, dll, node) carry an Authenticode signature? Reads the PE header's security
// directory: present means signed (whether Windows trusts the signer is another matter, which only Windows can say).
// null = not a Windows program file.
export function signedPe(buf) {
  try {
    if (!buf || buf.length < 0x40 || buf.readUInt16LE(0) !== 0x5a4d) return null; // MZ
    const pe = buf.readUInt32LE(0x3c);
    if (pe + 24 > buf.length || buf.readUInt32LE(pe) !== 0x00004550) return null; // PE\0\0
    const opt = pe + 24;
    const magic = buf.readUInt16LE(opt);
    const dirs = magic === 0x20b ? opt + 112 : magic === 0x10b ? opt + 96 : -1;
    if (dirs < 0) return null;
    const count = buf.readUInt32LE(dirs - 4);
    if (count < 5 || dirs + 5 * 8 > buf.length) return false;
    const at = buf.readUInt32LE(dirs + 4 * 8), size = buf.readUInt32LE(dirs + 4 * 8 + 4);
    return at > 0 && size > 0;
  } catch { return null; }
}
export const PE_FILE = /\.(exe|dll|node|sys|pyd)$/i;
// The Windows program files in a folder (and its sub-folders) without a signature, as paths relative to it.
export function unsignedIn(dir, { fsx = fs } = {}) {
  const out = [];
  const walk = (d, rel) => {
    for (const ent of fsx.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name), r = rel ? `${rel}/${ent.name}` : ent.name;
      if (ent.isDirectory()) walk(p, r);
      else if (PE_FILE.test(ent.name)) {
        let head;
        try { head = readHead(p, fsx); } catch { continue; }
        if (signedPe(head) === false) out.push(r);
      }
    }
  };
  walk(dir, '');
  return out.sort();
}
// The headers sit in the first few KB.
function readHead(p, fsx) {
  const fd = fsx.openSync(p, 'r');
  try { const b = Buffer.alloc(4096); const n = fsx.readSync(fd, b, 0, b.length, 0); return b.subarray(0, n); }
  finally { fsx.closeSync(fd); }
}

export function report(dirs, { fsx = fs } = {}) {
  const rows = [];
  for (const d of dirs) {
    if (!fsx.existsSync(d)) { rows.push({ dir: d, missing: true, files: [] }); continue; }
    rows.push({ dir: d, files: unsignedIn(d, { fsx }) });
  }
  return rows;
}
export function markdown(rows) {
  const n = rows.reduce((a, r) => a + r.files.length, 0);
  const out = [`### Unsigned Windows files: ${n}`, ''];
  if (!n) out.push('Every Windows program file is signed.');
  for (const r of rows) {
    if (r.missing) { out.push(`- \`${r.dir}\`: not there`); continue; }
    if (!r.files.length) continue;
    out.push(`- \`${r.dir}\`: ${r.files.length}`);
    for (const f of r.files.slice(0, 60)) out.push(`  - \`${f}\``);
    if (r.files.length > 60) out.push(`  - and ${r.files.length - 60} more`);
  }
  if (n) out.push('', 'Windows Smart App Control may stop these on PCs that have it on. They need signing before they can be trusted there (Bob: app/docs/SIGNING.md).');
  return out.join('\n') + '\n';
}

const isMain = process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, '/').split('/').pop());
if (isMain) {
  const args = process.argv.slice(2);
  const require_ = args.includes('--require');
  const si = args.indexOf('--summary');
  const summary = si >= 0 ? args[si + 1] : '';
  const dirs = args.filter((a, i) => !a.startsWith('--') && !(si >= 0 && i === si + 1));
  if (!dirs.length) { console.error('Usage: node lamplight/ci/check-signed.mjs <folder> [<folder>...] [--require] [--summary <file>]'); process.exit(2); }
  const rows = report(dirs);
  const text = markdown(rows);
  process.stdout.write(text);
  if (summary) { try { fs.appendFileSync(summary, text); } catch {} }
  const n = rows.reduce((a, r) => a + r.files.length, 0);
  if (require_ && (n || rows.some((r) => r.missing))) { console.error(`${n} unsigned Windows file(s): signing is required for this release.`); process.exit(1); }
}
