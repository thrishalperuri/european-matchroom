'use strict';
const byId = id => document.getElementById(id);
const embedded = id => JSON.parse(byId(id).textContent);
const fmt = (v, digits=1) => v == null ? '—' : Number(v).toFixed(digits);
const pct = v => fmt(100*v)+'%';
function fallback(img) {
  const src=img.dataset.fallback || '/static/crest.svg';
  if (img.getAttribute('src') !== src) img.src=src;
}
document.addEventListener('error', event => { if(event.target instanceof HTMLImageElement) fallback(event.target); }, true);
document.querySelectorAll('img').forEach(img=>{ if(img.complete && !img.naturalWidth) fallback(img); });
byId('jump').addEventListener('submit',event=>{
  event.preventDefault();
  const input=byId('teamSearch');
  const option=[...byId('team-list').options].find(o=>o.value.toLowerCase()===input.value.trim().toLowerCase());
  if(option) location.assign('/team/'+option.dataset.id);
  else { input.setCustomValidity('Choose a club from the list.'); input.reportValidity(); }
});
byId('teamSearch').oninput=e=>e.target.setCustomValidity('');
function element(tag,text,cls) {
  const node=document.createElement(tag);
  if(text!=null) node.textContent=text;
  if(cls) node.className=cls;
  return node;
}
function track(percent,cls) {
  const line=element('span',null,'track'), bar=element('b',null,cls);
  bar.style.width=percent+'%'; line.append(bar); return line;
}
async function post(url,body,signal) {
  const response=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal});
  if(!response.ok) throw new Error((await response.json()).error || 'Request failed.');
  return response.json();
}
if(byId('picker')) {
  const picker=byId('picker'), status=byId('status');
  const clubs=new Map([...byId('team-list').options].map(o=>[o.dataset.id,o]));
  const updateCrests=()=>['home','away'].forEach(side=>{
    const id=byId(side).value;
    byId(side+'-crest').src=clubs.get(id).dataset.crest;
    byId(side+'-crest').alt=clubs.get(id).value+' crest';
  });
  function render(d) {
    const f=d.features, p=d.probabilities, rates=d.poisson_goal_means;
    byId('fixture-info').textContent=(d.hypothetical?'Hypothetical fixture':'Matchday '+d.matchday)+' · '+d.fixture_date;
    const numbers=byId('probabilities'),bar=byId('prob-bar');
    numbers.replaceChildren();
    ['home','draw','away'].forEach((key,i)=>{
      const block=element('div');
      block.append(element('span',key.toUpperCase()),element('b',pct(p[key])));
      numbers.append(block);
      const seg=bar.children[i] || element('b',null,['cyan','gray','blue'][i]);
      if(!seg.parentNode) bar.append(seg);
      seg.style.width=(p[key]*100)+'%';
    });
    byId('scores').replaceChildren(...d.scorelines.map(s=>{
      const line=element('div',null,'score');
      line.append(element('b',s.home+' – '+s.away),track(s.probability*100,'cyan'),element('span',pct(s.probability)));
      return line;
    }));
    byId('th-home').textContent=d.home.name; byId('th-away').textContent=d.away.name;
    const money=v=>v==null?'—':'€'+fmt(v/1e6,0)+'m';
    const rows=[
      ['Elo · snapshot',fmt(d.home.elo_rating,0),fmt(d.away.elo_rating,0)],
      ['Rolling attack · EMA 5',fmt(f.home_xg_or_goals_ema5,2),fmt(f.away_xg_or_goals_ema5,2)],
      ['Rolling defence · EMA 5',fmt(f.home_xga_or_goals_ema5,2),fmt(f.away_xga_or_goals_ema5,2)],
      ['Expected goals · Poisson',fmt(rates.home,2),fmt(rates.away,2)],
      ['UCL rest days',fmt(f.home_ucl_rest_days,0),fmt(f.away_ucl_rest_days,0)],
      ['Squad value · snapshot',money(d.home.market_value_eur),money(d.away.market_value_eur)],
      ['Venue','Home advantage','Away']
    ];
    byId('tape').replaceChildren(...rows.map(row=>{const tr=element('tr'); row.forEach((v,i)=>tr.append(element(i?'td':'th',v))); return tr;}));
    byId('model-note').textContent='Model Elo gap (home − away): '+fmt(f.elo_difference,1)+'. Dated squad-value ratio: '+fmt(f.market_value_ratio,2)+'. Rolling form uses observed goals where xG is unavailable.'+(d.home.illustrative_ratings || d.away.illustrative_ratings?' Snapshot Elo and squad values are illustrative estimates.':'');
  }
  render(embedded('initial'));
  let pending;
  async function forecast() {
    if(pending) pending.abort();
    pending=new AbortController();
    updateCrests();
    byId('forecast-output').hidden=true;
    status.textContent='Updating forecast…';
    try {
      const result=await post('/api/predict',{home_team_id:Number(byId('home').value),away_team_id:Number(byId('away').value)},pending.signal);
      render(result); byId('forecast-output').hidden=false; status.textContent='';
    } catch(err) { if(err.name!=='AbortError') status.textContent=err.message; }
  }
  picker.onsubmit=e=>{e.preventDefault(); forecast();};
  picker.onchange=forecast;
  function quick(value) {
    if(!value) return;
    [byId('home').value,byId('away').value]=value.split(',');
    forecast();
  }
  document.querySelectorAll('[data-match]').forEach(b=>b.onclick=()=>quick(b.dataset.match));
  byId('fixtures').onchange=e=>quick(e.target.value);
}
function tabs(id,onSelect) {
  const group=byId(id);
  if(group) group.onclick=e=>{
    const button=e.target.closest('button');
    if(!button) return;
    group.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
    onSelect(button.textContent);
  };
}
if(byId('filter')) {
  let zone='All';
  function filter() {
    let visible=0;
    document.querySelectorAll('tr[data-zone]').forEach(r=>{
      r.hidden=!(zone==='All'||r.dataset.zone===zone)||!r.dataset.name.toLowerCase().includes(byId('filter').value.toLowerCase());
      if(!r.hidden) visible++;
    });
    byId('empty').hidden=visible!==0;
  }
  tabs('zones',z=>{zone=z;filter();}); byId('filter').oninput=filter;
  const stamp=document.querySelector('main time');
  stamp.textContent=new Date(stamp.dateTime).toLocaleString();
  byId('rerun').onclick=async()=>{
    const button=byId('rerun'), spin=button.querySelector('.spinner');
    button.disabled=true; spin.hidden=false; byId('status').textContent='Simulating the remaining fixtures…';
    try {
      const data=await post('/api/table/simulate',{iterations:5000});
      const rows=new Map([...document.querySelectorAll('tr[data-name]')].map(r=>[r.dataset.name,r]));
      for(const c of data.clubs) {
        const cells=rows.get(c.name).cells;
        cells[8].textContent=fmt(c.projected_mean_points);
        [c.direct_r16_pct,c.knockout_playoff_pct,c.eliminated_pct].forEach((v,i)=>cells[9+i].replaceChildren(fmt(v)+'%',track(v,['green','cyan','rose'][i])));
      }
      stamp.dateTime=data.generated_at; stamp.textContent=new Date(data.generated_at).toLocaleString();
      byId('status').textContent='Updated all 36 projections · 5,000 simulations.';
    } catch(err) {byId('status').textContent=err.message;}
    finally {button.disabled=false;spin.hidden=true;}
  };
}
tabs('positions',pos=>document.querySelectorAll('[data-position]').forEach(r=>r.hidden=pos!=='All'&&r.dataset.position!==pos));
if(window.Chart) {
  Chart.defaults.color='#b0c2da'; Chart.defaults.borderColor='#2b3953';
  const series=(label,data,color)=>({label,data,borderColor:color,backgroundColor:color+'33',pointRadius:4,tension:.25});
  if(byId('trend')) {
    const t=embedded('trend-data');
    const datasets=[
      series(t.metric+' for',t.matches.map(m=>m.attack),'#61dcff'),series(t.metric+' against',t.matches.map(m=>m.defence),'#ff90af')
    ];
    if(t.metric==='Goals' && t.matches.some(m=>m.xg_for!=null||m.xg_against!=null)){
      datasets.push(series('Observed xG for',t.matches.map(m=>m.xg_for),'#69e0b2'),
                    series('Observed xG against',t.matches.map(m=>m.xg_against),'#cca0ff'));
    }
    new Chart(byId('trend'),{type:'line',data:{labels:t.matches.map(m=>m.opponent),datasets},
      options:{responsive:true,maintainAspectRatio:false,scales:{y:{beginAtZero:true}}}});
  }
  if(byId('radar')) {
    const p=embedded('player-data'),keys=['goals','assists','xg'];
    new Chart(byId('radar'),{type:'radar',data:{labels:['Goals','Assists','xG'],datasets:[
      series(p.name,keys.map(k=>p.per90[k]),'#61dcff'),series('Position average',keys.map(k=>p.positional_averages[k]),'#a09aff')
    ]},options:{responsive:true,maintainAspectRatio:false,scales:{r:{beginAtZero:true}}}});
  }
}
