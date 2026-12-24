// node tests/test_userscript.cjs
const assert = require('node:assert');
const {parseName, sortFiles} = require('../userscript/cover-art-types-from-filenames.user.js');
const cases = [
  // written by MBscancrop
  ['01 Front.jpg', [1], ''], ['02 Front, Back, Spine.jpg', [1, 2, 6], ''], ['12 Medium, Matrix-Runout.jpg', [4, 15], ''],
  ['13 Medium (side A).jpg', [4], 'side A'], ['19 Other (numbering).png', [8], 'numbering'], ['03 Booklet (disc 14+R).jpg', [3], 'disc 14+R'],
  ['05 Tray [2].jpg', [9], ''], ['06 Raw-Unedited (a (b)) [3].pdf', [14], 'a (b)'], ['07 Top, Bottom, Panel.jpg', [48, 49, 81], ''],
  ['04 (page 3).jpg', [], 'page 3'], ['08.jpg', [], ''],
  // other usual spellings
  ['front.jpg', [1], ''], ['BACK.JPG', [2], ''], ['Front (1).jpg', [1], ''], ['Front + Back.png', [1, 2], ''], ['1_booklet.jpeg', [3], ''],
  ['Artist - Album - Front.jpg', [1], ''], ['matrix_runout (side B).jpg', [15], 'side B'], ['Front, Front.jpg', [1], ''],
  // must stay without a type
  ['Back to Black.jpg', [], ''], ['Front Line Assembly - Caustic Grip.jpg', [], ''], ['Front, unknown.jpg', [], ''],
  ['IMG_1234.jpg', [], ''], ['image2026-12-01-112438-1.jpg', [], ''], ['Album (Deluxe Edition).jpg', [], ''],
  ['constructor.jpg', [], ''], [').jpg', [], ''], ['', [], ''],
];
for (const [name, types, comment] of cases) {
  const r = parseName(name);
  assert.deepStrictEqual([r.types, r.comment], [types, comment], name);
}
const order = (...n) => sortFiles(n.map((name) => ({name}))).map((f) => f.name);
assert.deepStrictEqual(order('10 Back.jpg', '2 Booklet.jpg', '01 Front.jpg'), ['01 Front.jpg', '2 Booklet.jpg', '10 Back.jpg']);
assert.deepStrictEqual(order('b.jpg', '01 a.jpg'), ['b.jpg', '01 a.jpg']);
console.log(`${cases.length + 2} cases ok`);
