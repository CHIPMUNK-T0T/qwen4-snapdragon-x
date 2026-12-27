// 生成されたゲームを、DOM のまねをした環境で、人の打てる手を全部試す
const fs=require('fs'),vm=require('vm');const html=fs.readFileSync(process.argv[2],'utf8');const src=html.match(/<script>([\s\S]*)<\/script>/)[1];
function game(){
  class El{constructor(){this.children=[];this.cls=new Set();this.dataset={};this.h={};this.textContent='';this.disabled=false;const s=this;this.classList={add:(...c)=>c.forEach(x=>s.cls.add(x)),remove:(...c)=>c.forEach(x=>s.cls.delete(x)),toggle:(c,v)=>v?s.cls.add(c):s.cls.delete(c),contains:c=>s.cls.has(c)}}
    set className(v){this.cls.clear();v.split(' ').filter(Boolean).forEach(x=>this.cls.add(x))} get className(){return[...this.cls].join(' ')} set innerHTML(v){this.children=[]} appendChild(c){this.children.push(c)} addEventListener(k,f){(this.h[k]??=[]).push(f)} setAttribute(){} click(){if(!this.disabled)(this.h.click||[]).forEach(f=>f({currentTarget:this,target:this}))}}
  const ids={};let q=[],n=0;const document={getElementById:i=>ids[i]??=new El(),createElement:()=>new El()};
  vm.runInNewContext(src,{document,setTimeout:f=>{q.push([++n,f]);return n},clearTimeout:i=>{q=q.filter(x=>x[0]!==i)},console});
  return{ids,cells:()=>ids.board.children,run(){const p=q;q=[];p.forEach(x=>x[1]())},s(){return this.cells().map(c=>c.textContent||'.').join('')}};
}
const L=[[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]];const won=(s,p)=>L.filter(l=>l.every(i=>s[i]===p));let end={win:0,lose:0,draw:0},bad=0;
function walk(moves){const g=game();for(const m of moves){g.cells()[m].click();g.run()}const s=g.s(),o=won(s,'○'),x=won(s,'×');
  if(o.length||x.length||!s.includes('.')){const k=o.length?'win':x.length?'lose':'draw';end[k]++;const t=g.ids.status.textContent,hi=g.cells().map((c,i)=>c.cls.has('win-cell')?i:-1).filter(i=>i>=0),want=(o[0]||x[0]||[]);const msg={win:/あなたの勝ち/,lose:/コンピューターの勝ち/,draw:/引き分け/}[k];
    const cnt=[g.ids.winCount,g.ids.loseCount,g.ids.drawCount].map(e=>+e.textContent).join();if(!msg.test(t)||!want.every(i=>hi.includes(i))||(k==='draw'&&hi.length)||cnt!=={win:'1,0,0',lose:'0,1,0',draw:'0,0,1'}[k]){bad++;console.log('wrong ending',moves,t,hi,cnt)}
    g.ids.reset.click();if(g.s()!=='.........'){bad++;console.log('reset failed')}return}
  for(let i=0;i<9;i++)if(s[i]==='.')walk([...moves,i])}
walk([]);console.log('all human play:',JSON.stringify(end),'wrong endings',bad);
const g=game();g.cells()[0].click();g.ids.reset.click();g.run();console.log('restart while the computer is thinking:',g.s(),g.s()==='.........'?'ok':'BUG');
const h=game();h.cells()[0].click();h.cells()[1].click();h.run();console.log('second click while thinking:',h.s(),(h.s().match(/○/g)||[]).length===1?'ok':'BUG');
