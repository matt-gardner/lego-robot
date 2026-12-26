"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const {chosenView, secondsLeft, sftSentence, smooth} = require("../src/so101/dashboard/sft.js");

test("the state is said in plain words", () => {
  const data = {total: 1000, steps: [{step: 412}]};
  assert.equal(sftSentence({...data, state: "training"}), "Training: step 412 of 1,000");
  assert.equal(sftSentence({...data, state: "testing"}), "Testing on validation piles after step 412 of 1,000");
  assert.equal(sftSentence({state: "error"}), "Not running: error");
});

test("lines are averaged over the last steps, gaps are left out", () => {
  assert.deepEqual(smooth([[1, 2], [2, null], [3, 4], [4, 9]], 2), [[1, 2], [3, 3], [4, 6.5]]);
});

test("time left counts only the steps to come", () => {
  assert.equal(secondsLeft({total: 10, steps: [{step: 7, seconds: 3}, {step: 8, seconds: 3}]}), 6);
  assert.equal(secondsLeft({total: 10, steps: []}), null);
});

test("what ran last is shown unless the address says otherwise", () => {
  assert.deepEqual([chosenView("", true), chosenView("", false), chosenView("#rl", true), chosenView("#sft", false)], ["sft", "rl", "rl", "sft"]);
  assert.deepEqual([chosenView("#plan", true), chosenView("#plan-event-3", false)], ["plan", "plan"]);
});
