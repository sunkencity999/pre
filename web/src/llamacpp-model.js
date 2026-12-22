// PRE Web GUI — GGUF model resolver for llama.cpp
// Resolves model paths from Ollama's blob store or direct GGUF paths.

const fs = require('fs');
const path = require('path');
const os = require('os');
const { IS_WIN } = require('./platform');

// Where Ollama keeps its models, most likely place first. Linux has two: the
// system service keeps them under /usr/share/ollama, an `ollama serve` started
// by hand keeps them in the home folder, and a machine can have both.
function getOllamaModelsDirs() {
  // Ollama's own setting for a store that was moved (common on Windows, where
  // the models do not fit on the system drive)
  if (process.env.OLLAMA_MODELS) return [process.env.OLLAMA_MODELS];
  if (IS_WIN) return [path.join(process.env.USERPROFILE || os.homedir(), '.ollama', 'models')];
  const userPath = path.join(os.homedir(), '.ollama', 'models');
  if (process.platform !== 'linux') return [userPath];
  const servicePath = '/usr/share/ollama/.ollama/models';
  let hasService = false;
  try { hasService = fs.existsSync(servicePath); } catch {}
  return hasService ? [servicePath, userPath] : [userPath];
}

function getOllamaModelsDir() {
  return getOllamaModelsDirs()[0];
}

/**
 * Resolve an Ollama model tag to its GGUF blob path.
 * Ollama stores manifests at: manifests/registry.ollama.ai/library/<model>/<tag>
 * Each manifest has layers with digest hashes pointing to blobs/ files.
 *
 * @param {string} tag - Ollama model tag (e.g. 'pre-gemma4', 'gemma4:26b-a4b-it-q8_0')
 * @returns {string|null} Absolute path to the GGUF blob, or null
 */
function resolveOllamaModel(tag) {
  for (const modelsDir of getOllamaModelsDirs()) {
    const found = _resolveIn(modelsDir, tag);
    if (found) return found;
  }
  return null;
}

function _resolveIn(modelsDir, tag) {
  // Parse tag: "model:tag" or just "model" (defaults to "latest")
  let [modelName, modelTag] = tag.includes(':') ? tag.split(':') : [tag, 'latest'];

  // Try manifests directory
  const manifestPath = path.join(modelsDir, 'manifests', 'registry.ollama.ai', 'library', modelName, modelTag);
  try {
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
    // Find the model layer (mediaType contains 'model' or is the largest layer)
    const layers = manifest.layers || [];
    const modelLayer = layers.find(l =>
      l.mediaType?.includes('model') ||
      l.mediaType?.includes('gguf')
    ) || layers.reduce((a, b) => (a.size || 0) > (b.size || 0) ? a : b, {});

    if (modelLayer?.digest) {
      // Digest format: "sha256:abc123..." → blob at blobs/sha256-abc123...
      const blobName = modelLayer.digest.replace(':', '-');
      const blobPath = path.join(modelsDir, 'blobs', blobName);
      if (fs.existsSync(blobPath)) {
        return blobPath;
      }
    }
  } catch {}

  return null;
}

/**
 * Resolve a model name or path to an absolute GGUF file path.
 * Accepts: absolute path, Ollama tag, or model name.
 *
 * @param {string} nameOrPath
 * @returns {string|null}
 */
function resolveModelPath(nameOrPath) {
  if (!nameOrPath) return null;

  // If it looks like an absolute path, verify it exists
  if (path.isAbsolute(nameOrPath)) {
    return fs.existsSync(nameOrPath) ? nameOrPath : null;
  }

  // If it has a file extension, try as relative path
  if (nameOrPath.endsWith('.gguf')) {
    const abs = path.resolve(nameOrPath);
    return fs.existsSync(abs) ? abs : null;
  }

  // Try as Ollama model tag
  return resolveOllamaModel(nameOrPath);
}

/**
 * List available GGUF models from Ollama's store.
 * Returns array of { name, tag, path, size } objects.
 */
function listAvailableModels() {
  const models = [];
  const seen = new Set();
  for (const modelsDir of getOllamaModelsDirs()) _listIn(modelsDir, models, seen);
  return models;
}

function _listIn(modelsDir, models, seen) {
  const manifestsDir = path.join(modelsDir, 'manifests', 'registry.ollama.ai', 'library');

  try {
    const modelDirs = fs.readdirSync(manifestsDir);
    for (const modelName of modelDirs) {
      const tagDir = path.join(manifestsDir, modelName);
      try {
        const tags = fs.readdirSync(tagDir);
        for (const tag of tags) {
          const fullTag = `${modelName}:${tag}`;
          if (seen.has(fullTag)) continue;
          const ggufPath = _resolveIn(modelsDir, fullTag);
          if (ggufPath) {
            seen.add(fullTag);
            let size = 0;
            try { size = fs.statSync(ggufPath).size; } catch {}
            models.push({
              name: modelName,
              tag,
              fullTag,
              path: ggufPath,
              sizeGB: (size / (1024 * 1024 * 1024)).toFixed(1),
            });
          }
        }
      } catch {}
    }
  } catch {}
}

/**
 * The model to serve when the settings name none: the Gemma 4 build the
 * installer pulled through Ollama (the larger quantization when both are
 * there), else PRE's own Ollama model.
 * @returns {{ tag: string, path: string }|null}
 */
function defaultModel() {
  const models = listAvailableModels();
  const rank = (m) => {
    if (m.name === 'gemma4' && /^26b/.test(m.tag)) return /q8/i.test(m.tag) ? 0 : 1;
    if (m.name === 'pre-gemma4') return 2;
    return -1;
  };
  const best = models.filter(m => rank(m) >= 0).sort((a, b) => rank(a) - rank(b))[0];
  return best ? { tag: best.fullTag, path: best.path } : null;
}

module.exports = { resolveOllamaModel, resolveModelPath, listAvailableModels, getOllamaModelsDir, getOllamaModelsDirs, defaultModel };
