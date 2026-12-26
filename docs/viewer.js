// Every head was rendered twice, with the encoder alone and after tuning, from PITCHES x YAWS cameras.
// One file holds all yaw angles of one pitch, COLS tiles per row.
const PEOPLE = ['69781', '69617', '69104', '69940', '69759', '69521', '69371'];
const YAWS = 36, PITCHES = 5, COLS = 6, TILE = 448;
const canvas = document.getElementById('head'), photo = document.getElementById('photo');
const context = canvas.getContext('2d'), sheets = {};
let person, version = 'tuned', yaw = .5, pitch = .5;   // yaw: 0 looks right, 1 looks left; pitch: 0 looks down, 1 looks up
let resting = true, last = null, dragged = 0;         // last: where the pointer was, while it is down

function sheet(folder, row) {
  const file = `assets/${folder}/${person}_${row}.webp`;
  if (!sheets[file]) {
    sheets[file] = new Image();
    sheets[file].onload = draw;
    sheets[file].src = file;
  }
  return sheets[file];
}

function draw() {
  const row = Math.round(pitch * (PITCHES - 1)), i = Math.round(yaw * (YAWS - 1));
  const middle = (PITCHES - 1) / 2, ready = image => image.complete && image.naturalWidth;
  const image = [sheet(version, row), sheet(version, middle)].find(ready);
  sheet(version === 'tuned' ? 'encoder' : 'tuned', row);    // load the other version too, for a quick switch
  if (!image) return;
  context.drawImage(image, i % COLS * TILE, Math.floor(i / COLS) * TILE, TILE, TILE, 0, 0, TILE, TILE);
}

function press(group, value) {
  for (const b of document.querySelectorAll(`#${group} button`)) b.setAttribute('aria-pressed', b.value === value);
}

function choose(name) {
  person = name;
  photo.src = `assets/${name}.jpg`;
  press('people', name);
  context.clearRect(0, 0, TILE, TILE);
  draw();
}

function show(name) {
  version = name;
  press('versions', name);
  draw();
}

const clamp = x => Math.min(1, Math.max(0, x));
function turn(dx, dy) {
  resting = false;
  yaw = clamp(yaw + dx);
  pitch = clamp(pitch + dy);
  draw();
}

for (const name of PEOPLE) {
  const button = document.createElement('button');
  button.value = name;
  button.setAttribute('aria-label', `Photo ${PEOPLE.indexOf(name) + 1} of ${PEOPLE.length}`);
  button.innerHTML = `<img src="assets/${name}.jpg" alt="" width="58" height="58">`;
  button.onclick = () => choose(name);
  document.getElementById('people').append(button);
}
for (const b of document.querySelectorAll('#versions button')) b.onclick = () => show(b.value);
canvas.onpointerdown = e => {
  canvas.setPointerCapture(e.pointerId);
  last = e;
  dragged = 0;
};
canvas.onpointermove = e => {
  if (!last || !e.buttons) return;       // no button: a right click opened the menu
  const dx = e.clientX - last.clientX, dy = e.clientY - last.clientY;
  last = e;
  dragged += Math.abs(dx) + Math.abs(dy);
  if (dx || dy) turn(-dx / canvas.clientWidth, -dy / canvas.clientWidth);
};
canvas.onpointerup = canvas.onpointercancel = () => { last = null; };
canvas.onclick = () => { if (dragged < 5) show(version === 'tuned' ? 'encoder' : 'tuned'); };
canvas.onkeydown = e => {
  const move = { ArrowLeft: [.03, 0], ArrowRight: [-.03, 0], ArrowUp: [0, .25], ArrowDown: [0, -.25] }[e.key];
  if (move) { turn(...move); e.preventDefault(); }
};
choose(PEOPLE[0]);
show(version);

document.getElementById('copy').onclick = async e => {
  await navigator.clipboard.writeText(document.getElementById('bibtex').textContent);
  e.target.textContent = 'Copied';
};

// Sway slowly until the visitor takes over.
if (!matchMedia('(prefers-reduced-motion: reduce)').matches) requestAnimationFrame(function sway(t) {
  if (!resting) return;
  yaw = .5 + .42 * Math.sin(t / 1600);
  draw();
  requestAnimationFrame(sway);
});
