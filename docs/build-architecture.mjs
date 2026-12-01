// Build docs/architecture.html from architecture.src.html + the artifact-layout kit (inlined, page stays self-contained).
//   node docs/build-architecture.mjs [kitDir]
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';

const here = dirname(fileURLToPath(import.meta.url));
const kit = process.argv[2] || join(homedir(), '.claude/skills/artifact-layout/kit');
const src = readFileSync(join(here, 'architecture.src.html'), 'utf8');
const out = src
  .replace('/*KIT_CSS*/', () => readFileSync(join(kit, 'layout-kit.css'), 'utf8'))
  .replace('/*KIT_JS*/', () => readFileSync(join(kit, 'layout-kit.js'), 'utf8'));
writeFileSync(join(here, 'architecture.html'), out);
console.log(`docs/architecture.html (${out.length} bytes)`);
