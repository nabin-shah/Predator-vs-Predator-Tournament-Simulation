/* Runs the simulation off the main thread and sends a compact snapshot after every round. */
importScripts('sim.js');

let sim = null;
let running = false;
let delayMs = 0;
let options = {};

function snapshot() {
  const pack = (team) => {
    const xy = new Uint8Array(team.predators.length * 2);
    team.predators.forEach((p, i) => { xy[2 * i] = p.x; xy[2 * i + 1] = p.y; });
    return xy;
  };
  const blue = pack(sim.blue), red = pack(sim.red);
  postMessage({
    type: 'frame', round: sim.round, result: sim.result, blue, red,
    peak: sim.peak, names: { blue: sim.blue.name, red: sim.red.name },
    killed: sim.blue.killed + sim.red.killed,
  }, [blue.buffer, red.buffer]);
}

function loop() {
  if (!running || !sim) return;
  sim.step();
  snapshot();
  if (sim.result !== null) { running = false; postMessage({ type: 'state', running }); return; }
  setTimeout(loop, delayMs);
}

onmessage = async ({ data }) => {
  if (data.type === 'init') {
    const res = await fetch(data.modelUrl);
    const model = new PvP.ActorCritic(await res.json());
    options = data.options || {};
    sim = new PvP.Simulation(model, options);
    snapshot();
    postMessage({ type: 'ready' });
  } else if (data.type === 'start') {
    if (!running && sim && sim.result === null) { running = true; postMessage({ type: 'state', running }); loop(); }
  } else if (data.type === 'pause') {
    running = false; postMessage({ type: 'state', running });
  } else if (data.type === 'reset') {
    running = false;
    if (data.options) { options = data.options; sim = new PvP.Simulation(sim.model, options); } else sim.reset();
    snapshot();
    postMessage({ type: 'state', running });
  } else if (data.type === 'speed') {
    delayMs = data.delayMs;
  }
};
