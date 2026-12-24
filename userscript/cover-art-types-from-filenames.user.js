// ==UserScript==
// @name         MB: Cover Art Types from Filenames
// @namespace    https://github.com/proto-beep/MBscancrop
// @version      1.0.0
// @description  Fills types and comments of cover art uploads from the file names, e.g. "02 Front, Back, Spine (disc 1).jpg", and sorts the files by their number. Never submits anything.
// @description:de Trägt beim Hochladen von Cover Art Typen und Kommentare aus den Dateinamen ein, z. B. „02 Front, Back, Spine (disc 1).jpg“, und sortiert nach der Nummer. Sendet nie etwas ab.
// @author       proto-beep
// @license      CC0-1.0
// @homepageURL  https://github.com/proto-beep/MBscancrop
// @supportURL   https://github.com/proto-beep/MBscancrop/issues
// @downloadURL  https://raw.githubusercontent.com/proto-beep/MBscancrop/main/userscript/cover-art-types-from-filenames.user.js
// @updateURL    https://raw.githubusercontent.com/proto-beep/MBscancrop/main/userscript/cover-art-types-from-filenames.user.js
// @match        *://musicbrainz.org/release/*/add-cover-art*
// @match        *://*.musicbrainz.org/release/*/add-cover-art*
// @grant        none
// @run-at       document-start
// ==/UserScript==

(function () {
  'use strict';

  // IDs instead of labels: the labels on the page are translated.
  const TYPES = {
    __proto__: null,
    'front': 1, 'back': 2, 'booklet': 3, 'medium': 4, 'obi': 5, 'spine': 6, 'track': 7, 'other': 8, 'tray': 9,
    'sticker': 10, 'poster': 11, 'liner': 12, 'watermark': 13, 'raw/unedited': 14, 'raw': 14, 'unedited': 14,
    'matrix/runout': 15, 'matrix': 15, 'runout': 15, 'top': 48, 'bottom': 49, 'panel': 81,
  };

  /** "Front, Back + Spine" → [1, 2, 6]; null as soon as one part is not a type. */
  function readTypes(text) {
    const parts = text.split(/\s*[,;+&]\s*/).map((x) => x.trim().toLowerCase().replace(/\s*[-_/]\s*/g, '/'));
    const ids = parts.map((x) => TYPES[x]);
    return ids.every(Boolean) ? [...new Set(ids)] : null;
  }

  /** Splits a round bracket (also a nested one) off the end of the name. */
  function splitComment(text) {
    if (!text.endsWith(')')) return [text, ''];
    let depth = 0;
    for (let i = text.length - 1; i >= 0; i--) {
      if (text[i] === ')') depth++;
      if (text[i] === '(' && --depth === 0) return [text.slice(0, i).trim(), text.slice(i + 1, -1).trim()];
    }
    return [text, ''];
  }

  /**
   * Reads "{number} {types} ({comment}) [{copy}].ext". Titles in front are allowed when " - " separates them
   * ("Artist - Album - Front.jpg"). Only whole parts count, so "Back to Black.jpg" has no type.
   */
  function parseName(name) {
    let text = name.replace(/\.[a-z0-9]{2,5}$/i, '').trim().replace(/\s*\[\d+\]$/, '');
    let comment;
    [text, comment] = splitComment(text);
    if (/^\d+$/.test(comment)) comment = '';            // "Front (1)": a second download, not a comment
    const number = /^(\d+)(?:[\s._-]+|$)/.exec(text);
    if (number) text = text.slice(number[0].length).trim();
    const types = text === '' ? [] : readTypes(text) || readTypes(text.split(' - ').pop());
    const known = types !== null && (types.length > 0 || number !== null);
    return {number: number ? Number(number[1]) : null, types: types || [], comment: known ? comment : ''};
  }

  /** Files that all start with a number are put in order; the browser hands them over in any order. */
  function sortFiles(files) {
    const list = [...files];
    const numbers = list.map((f) => parseName(f.name).number);
    if (numbers.includes(null)) return list;
    return list.map((f, i) => [numbers[i], i, f]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[2]);
  }

  if (typeof document === 'undefined') {
    module.exports = {parseName, sortFiles};
    return;
  }

  const german = () => document.documentElement.lang.startsWith('de');
  const rows = () => [...document.querySelectorAll('#add-cover-art tbody > tr')].filter((r) => r.querySelector('input.type'));

  function fillRow(row) {
    const name = row.querySelector('.file-info span[data-bind*="name"]')?.textContent ?? '';
    const boxes = [...row.querySelectorAll('input.type')];
    const field = row.querySelector('input.comment');
    const {types, comment} = parseName(name);
    if (boxes.some((b) => b.checked) || field.value) return null;      // already filled by another script
    for (const box of boxes) {
      if (types.includes(Number(box.value))) box.click();
    }
    if (comment) {
      field.value = comment;
      field.dispatchEvent(new Event('change', {bubbles: true}));
    }
    return boxes.some((b) => b.checked) ? null : name;
  }

  function report(count, open) {
    let box = document.getElementById('types-from-filenames');
    if (!box) {
      box = document.createElement('p');
      box.id = 'types-from-filenames';
      box.setAttribute('role', 'status');
      box.style.cssText = 'margin: 8px 0; padding: 6px 10px; border-left: 4px solid #ba478f; background: #f5f0f4; color: #222';
      document.querySelector('.add-files.row').after(box);
    }
    const text = german()
      ? `Aus den Dateinamen: ${count - open.length} von ${count} Bildern haben einen Typ.`
      : `From the file names: ${count - open.length} of ${count} images have a type.`;
    const rest = german() ? ' Bitte selbst wählen: ' : ' Please choose yourself: ';
    box.textContent = text + (open.length ? rest + open.join(' · ') : '');
  }

  /** Runs once the page itself has added the files; only the new rows are touched, so changes by hand stay. */
  function filesAdded() {
    const before = new Set(rows());
    setTimeout(() => {
      const added = rows().filter((r) => !before.has(r));
      if (added.length) report(added.length, added.map(fillRow).filter((x) => x !== null));
    });
  }

  function asTransfer(files) {
    const t = new DataTransfer();
    files.forEach((f) => t.items.add(f));
    return t;
  }

  // Capturing on window: before the listeners of the page.
  window.addEventListener('change', (ev) => {
    if (!ev.target.matches?.('input.add-files[type=file]')) return;
    const files = sortFiles(ev.target.files);
    if (files.some((f, i) => f !== ev.target.files[i])) ev.target.files = asTransfer(files).files;
    filesAdded();
  }, true);

  const own = new WeakSet();
  window.addEventListener('drop', (ev) => {
    const zone = ev.target.closest?.('#drop-zone');
    if (!zone || !ev.dataTransfer?.files.length) return;
    const files = sortFiles(ev.dataTransfer.files);
    if (own.has(ev) || files.every((f, i) => f === ev.dataTransfer.files[i])) return void filesAdded();
    ev.preventDefault();
    ev.stopImmediatePropagation();
    const sorted = new DragEvent('drop', {bubbles: true, cancelable: true, dataTransfer: asTransfer(files)});
    own.add(sorted);
    zone.dispatchEvent(sorted);
  }, true);
})();
