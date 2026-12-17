import assert from 'node:assert/strict';
import test from 'node:test';
import { PlayerLock } from '../src/playerLock.ts';

function pose(x, width = 0.1) {
  const points = Array.from({ length: 33 }, () => ({ x, y: 0.4, visibility: 1 }));
  points[11].x += width / 2;
  points[12].x -= width / 2;
  return points;
}

test('pick the center player even when a larger spectator appears first', () => {
  const lock = new PlayerLock();
  const player = pose(0.5);
  assert.equal(lock.select([pose(0.8, 0.3), player], 100), player);
});

test('reject a partial arm but accept a seated player with hidden hips', () => {
  const lock = new PlayerLock();
  const partial = pose(0.5);
  partial[11].visibility = 0.1;
  assert.equal(lock.select([pose(0.06), partial], 0), null);
  const seated = pose(0.55);
  seated[23].visibility = seated[24].visibility = 0.1;
  assert.equal(lock.select([seated], 33), seated);
});

test('follow movement through reordered results and reacquire after loss', () => {
  const lock = new PlayerLock();
  lock.select([pose(0.5)], 0);
  lock.select([pose(0.34)], 33);
  const moving = pose(0.24);
  assert.equal(lock.select([pose(0.5), moving], 67), moving);
  const next = pose(0.6);
  assert.equal(lock.select([next], 100), null);
  assert.equal(lock.select([next], 500), next);
});
