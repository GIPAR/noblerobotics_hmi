/** Resolve the repository's declared dev dependency, independently of the caller's cwd. */
const path = require('node:path');
const {createRequire} = require('node:module');
const frontendRequire = createRequire(path.resolve(__dirname, '../frontend/package.json'));
module.exports = frontendRequire('playwright');
