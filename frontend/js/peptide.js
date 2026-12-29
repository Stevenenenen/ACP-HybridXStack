// Decorative peptide motif, drawn locally. Coordinates are illustrative.
(function(){
 const canvas=document.querySelector('#molecule'),c=canvas.getContext('2d');
 c.scale(2,2);
 let seed=43;
 const rand=()=>((seed=seed*16807%2147483647)/2147483647);
 const gradient=(x,y,r,col)=>{
 let g=c.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,col);g.addColorStop(1,col.slice(0,7)+'00');c.fillStyle=g;c.fillRect(0,0,800,200);
 };
 gradient(370,80,235,'#a6f5ec44');gradient(606,120,225,'#bbc1fa48');
 function line(a,b,color,w){
  c.beginPath();c.moveTo(a.x,a.y);c.lineTo(b.x,b.y);c.lineWidth=w;c.strokeStyle=color;c.stroke();
 }
 function disk(x,y,r,fill){
  c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=fill;c.fill();
 }
 let cloud=Array.from({length:114},()=>({x:40+rand()*756,y:rand()*210}));
 cloud.forEach((a,i)=>{
  cloud.slice(i+1).forEach(b=>{if(Math.hypot(a.x-b.x,a.y-b.y)<65)line(a,b,'#709fcb42',1)});
  disk(a.x,a.y,1+rand()*3,a.x<460?'#60bdc27a':'#8e8cdc6d');
 });
 let ops=[];
 const hues=[['#8ff1e5','#12beb0','#008e86','#006466'],['#9bd6ff','#3c99de','#256ab4','#1b4d89'],['#d5c5ff','#9577e5','#6f4bc6','#473193'],['#ffffff','#e6eef9','#b8c9df','#96aaca']];
 function bead(x,y,z,r,h){
   let a={x,y,z,r,h};ops.push([z,()=>{
    let g=c.createRadialGradient(x-r*.32,y-r*.4,0,x,y,r);
    [0,.37,.76,1].forEach((t,i)=>g.addColorStop(t,hues[h][i]));
    disk(x,y,r,g);
    disk(x-r*.33,y-r*.43,r*.15,'#ffffff80');
   }]);return a;
 }
 function link(a,b,w){
  ops.push([Math.min(a.z,b.z)-.01,()=>{
   const t=Math.atan2(b.y-a.y,b.x-a.x),dx=Math.sin(t)*w/2,dy=-Math.cos(t)*w/2;
   let g=c.createLinearGradient(a.x+dx,a.y+dy,a.x-dx,a.y-dy);
   let h=a.h;
   g.addColorStop(0,hues[h][2]);g.addColorStop(.3,hues[h][0]);g.addColorStop(.64,hues[h][1]);g.addColorStop(1,hues[h][3]);
   line(a,b,g,w)
  }])
 }
 let prev;
 for(let i=0;i<=39;i++){
  const t=i*.52+.63, x=139+14.45*i+23*Math.sin(t),y=100+32*Math.cos(t)+18*Math.sin(i*.26-.7),z=Math.sin(t);
  const h=i<14?0:i<24?1:2,r=10.3+3*z+(i%3===0?3:0);
  const a=bead(x,y,z,r,h);
  if(prev)link(prev,a,7); prev=a;
  if(i%2===0){
    let ang=t*.93+(i%4===0?0:3.12),s=Math.sign(y-100);
    let b=bead(x+Math.cos(ang)*24,y+s*(18+rand()*15),z+.12,6+rand()*4,i%6===2?3:h);
    link(a,b,4.5);
    if(i%6!==4){
      let d=bead(b.x+(rand()>.5?1:-1)*19,b.y+s*14,z+.2,5+rand()*2,3);link(b,d,3.5)
    }
  }
 }
 ops.sort((a,b)=>a[0]-b[0]).forEach(op=>op[1]());
})();
