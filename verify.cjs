const assert=require('node:assert/strict');
const {predict,features}=require('./dist/infer.js');
const vm=require('node:vm'),fs=require('node:fs');
const {m,t}=vm.runInNewContext(fs.readFileSync('./dist/model.js','utf8')+'\n;({m:MODEL,t:METRICS})');
assert.deepEqual(features(Array(4096).fill(0)),Array(128).fill(0));
for(const row of t.demo){
 const a=predict(m,row.features); assert(Math.abs(a.reduce((x,y)=>x+y)-1)<1e-10);
 for(let i=0;i<a.length;i++) assert(Math.abs(a[i]-row.probs[i])<1e-10);
 assert.equal(m.labels[a.indexOf(Math.max(...a))],row.label);
}
console.log('Feature shape, normalized probabilities and Python/JS inference parity: pass (3 samples).');
