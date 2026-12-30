import { readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { promisify } from "node:util";
import { gzip } from "node:zlib";
import { defineConfig, type Plugin } from "vite";

/** Models shrink to a third when zipped, but most servers send .glb files as they are: store them zipped. */
function zipModels(): Plugin {
  let folder = "";
  return {
    name: "zip-models",
    apply: "build",
    configResolved: (config) => void (folder = join(config.root, config.build.outDir, "world")),
    async closeBundle() {
      const names = readdirSync(folder, { recursive: true, encoding: "utf8" }).filter((name) => /\.(glb|json|hdr)$/.test(name));
      await Promise.all(
        names.map(async (name) => {
          const file = join(folder, name);
          writeFileSync(`${file}.gz`, await promisify(gzip)(readFileSync(file), { level: 9 }));
          rmSync(file);
        }),
      );
    },
  };
}

export default defineConfig({ base: "./", plugins: [zipModels()], build: { target: "es2022", chunkSizeWarningLimit: 3000, license: { fileName: "licenses.md" } } });
