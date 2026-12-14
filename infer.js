function features(pixels) {
  const out=[];
  for(let y=0;y<64;y+=8) for(let x=0;x<64;x+=8){
    let sum=0,sq=0,lap=0;
    for(let i=0;i<8;i++)for(let j=0;j<8;j++){
      const k=(y+i)*64+x+j,v=pixels[k]; sum+=v;sq+=v*v;
      if(i&&i<7&&j&&j<7)lap+=Math.abs(4*v-pixels[k-64]-pixels[k+64]-pixels[k-1]-pixels[k+1]);
    }
    out.push(4*Math.sqrt(Math.max(0,sq/64-(sum/64)**2)),5*lap/36);
  }
  return out;
}
function predict(m, f) {
  let x=f.map((v,i)=>(v-m.mean[i])/m.scale[i]);
  for(let l=0;l<m.weights.length;l++){
    const w=m.weights[l];
    x=m.bias[l].map((b,j)=>{
      const z=x.reduce((s,v,i)=>s+v*w[i][j],b);
      return l<m.weights.length-1?Math.max(0,z):z;
    });
  }
  const e=x.map(v=>Math.exp(v-Math.max(...x)));
  return e.map(v=>v/e.reduce((a,b)=>a+b,0));
}
if(typeof module!=='undefined')module.exports={predict,features};
