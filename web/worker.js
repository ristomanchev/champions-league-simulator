import { simulate } from "./sim.js";

let data;
onmessage = ({ data: message }) => {
  if (message.data) data = message.data;
  postMessage({ id: message.id, result: simulate(data, message.picks, message.sims) });
};
