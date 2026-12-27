import {useMemo,useState} from "react";
import {Search,Database,SlidersHorizontal,ArrowUpRight,GitCompareArrows,Sparkles,Activity,CheckCircle2,AlertCircle,LoaderCircle} from "lucide-react";
type Dataset={id:string;provider:string;name:string;description?:string|null;url?:string|null;license?:string|null;instances?:number|null;features_count?:number|null;features:string[];target?:string|null;task?:string|null;missing_values?:string|null;metadata:Record<string,unknown>;compatibility_score:number;scores:Record<string,number>;explanation:string};
type ComparisonField="provider"|"name"|"compatibility_score"|"description"|"task"|"instances"|"features_count"|"features"|"target"|"license"|"missing_values"|"url";
type ComparisonDataset=Pick<Dataset,ComparisonField>;
type Comparison={fields:ComparisonField[];datasets:ComparisonDataset[]};
type Status={status:string;count:number;errors:string[]};
const API=import.meta.env.VITE_API_URL||"http://127.0.0.1:8000";
const providers=["huggingface","openml","uci"];
const labels:Record<string,string>={huggingface:"Hugging Face",openml:"OpenML",uci:"UCI"};
const comparisonLabels:Record<ComparisonField,string>={provider:"Provider",name:"Name",compatibility_score:"Compatibility Score",description:"Description",task:"Task",instances:"Instances",features_count:"Features Count",features:"Features",target:"Target",license:"License",missing_values:"Missing Values",url:"URL"};
function comparisonValue(field:ComparisonField,value:unknown):React.ReactNode{
 if(value===null||value===undefined||(typeof value==="string"&&!value.trim()))return "Not provided";
 if(field==="features"&&Array.isArray(value))return value.length?<ul className="comparison-features">{value.map((feature:string,index:number)=><li key={`${feature}-${index}`}>{feature}</li>)}</ul>:"Not provided";
 if(Array.isArray(value))return value.length?value.join(", "):"Not provided";
 if(typeof value==="object")return JSON.stringify(value);
 return field==="compatibility_score"?`${value} / 100`:String(value);
}
function asObject(value:unknown):Record<string,unknown>{return value&&typeof value==="object"&&!Array.isArray(value)?value as Record<string,unknown>:{}}
function firstProvided(...values:unknown[]):unknown{return values.find(value=>value!==null&&value!==undefined&&!(typeof value==="string"&&!value.trim())&&!(Array.isArray(value)&&value.length===0))}
function numericValue(value:unknown):number|null{
 if(typeof value==="number"&&Number.isFinite(value))return value;
 if(typeof value==="string"&&value.trim()&&Number.isFinite(Number(value)))return Number(value);
 return null;
}
function displayText(value:unknown):string|null{
 if(typeof value==="string")return value.trim()||null;
 if(typeof value==="number"||typeof value==="boolean")return String(value);
 if(Array.isArray(value)){const parts=value.map(displayText).filter((part):part is string=>!!part);return parts.length?parts.join(", "):null;}
 if(value&&typeof value==="object"){const object=asObject(value);return displayText(object.name)||displayText(object.value)||JSON.stringify(object);}
 return null;
}
function featureNames(value:unknown):string[]{
 const object=asObject(value);
 const rows:unknown[]=Array.isArray(value)?value:Array.isArray(object.features)?object.features:Array.isArray(object.columns)?object.columns:[];
 const names=rows.map((item:unknown)=>typeof item==="string"?item:asObject(item).name).filter((name):name is string=>typeof name==="string"&&!!name.trim());
 return [...new Map(names.map(name=>[name.toLocaleLowerCase(),name.trim()])).values()];
}
function normalizeDataset(value:unknown):Dataset{
 const raw=asObject(value),metadata=asObject(raw.metadata),hf=asObject(metadata.huggingface_api),hfDetail=asObject(metadata.huggingface_detail_api);
 const card=asObject(firstProvided(hfDetail.cardData,hf.cardData)),viewer=asObject(metadata.dataset_viewer),openml=asObject(metadata.openml_description),uci=asObject(metadata.uci_api);
 const openmlQualities=asObject(metadata.quality_metrics),openmlListing=asObject(metadata.openml_listing);
 const viewerConfigs=Array.isArray(viewer.configurations)?viewer.configurations.map(asObject):[];
 const selectedConfig=viewer.selected_config;
 const viewerConfig=viewerConfigs.find(config=>config.config===selectedConfig)||viewerConfigs[0]||{};
 const availableFeatures=firstProvided(raw.features,viewer.features,metadata.feature_metadata,metadata.variables,card.features);
 const rawVariables=Array.isArray(metadata.variables)?metadata.variables:[];
 const uciFeatureNames=rawVariables.filter(item=>String(asObject(item).role||"").toLowerCase()==="feature").map(item=>asObject(item).name);
 const tasks=Array.isArray(uci.tasks)?uci.tasks:typeof uci.tasks==="string"?[uci.tasks]:[];
 const tags=[...(Array.isArray(hf.tags)?hf.tags:[]),...(Array.isArray(hfDetail.tags)?hfDetail.tags:[])].filter((tag):tag is string=>typeof tag==="string");
 const taskTag=tags.find(tag=>tag.toLowerCase().startsWith("task_categories:")||tag.toLowerCase().startsWith("task_ids:"));
 const description=firstProvided(raw.description,hf.description,hfDetail.description,card.description,openml.description,openmlListing.description,uci.abstract,uci.description,asObject(uci.additional_info).summary);
 const features=featureNames(availableFeatures);
 const scores:Record<string,number>={};
 for(const [key,value] of Object.entries(asObject(raw.scores))){const score=numericValue(value);if(score!==null)scores[key]=score;}
 return {
  id:displayText(raw.id)||"",
  provider:displayText(raw.provider)||"",
  name:displayText(raw.name)||"Unknown dataset",
  description:typeof description==="string"?description:null,
  url:displayText(raw.url),
  license:displayText(firstProvided(raw.license,card.license,openml.licence,openml.license,uci.license,tags.find(tag=>tag.toLowerCase().startsWith("license:"))?.split(":").slice(1).join(":"))),
  instances:numericValue(firstProvided(raw.instances,hf.num_rows,hfDetail.num_rows,card.num_rows,viewerConfig.num_rows,openmlQualities.NumberOfInstances,openmlListing.NumberOfInstances,uci.num_instances)),
  features_count:numericValue(firstProvided(raw.features_count,hf.features_count,hfDetail.features_count,viewerConfig.num_columns,openmlQualities.NumberOfFeatures,openmlListing.NumberOfFeatures,uci.num_features)),
  features:features.length?features:featureNames(uciFeatureNames),
  target:displayText(firstProvided(raw.target,openml.default_target_attribute,openmlListing.default_target_attribute,uci.target_col,rawVariables.filter(item=>String(asObject(item).role||"").toLowerCase()==="target").map(item=>asObject(item).name))),
  task:displayText(firstProvided(raw.task,taskTag?.split(":").slice(1).join(":"),tasks)),
  missing_values:displayText(firstProvided(raw.missing_values,uci.has_missing_values,openmlQualities.NumberOfMissingValues)),
  metadata,
  scores,
  compatibility_score:numericValue(raw.compatibility_score)??0,
  explanation:typeof raw.explanation==="string"?raw.explanation:"",
 };
}
function App(){
 const [query,setQuery]=useState(""); const [selected,setSelected]=useState(providers); const [results,setResults]=useState<Dataset[]>([]);
 const [statuses,setStatuses]=useState<Record<string,Status>>({}); const [busy,setBusy]=useState(false); const [error,setError]=useState("");
 const [sort,setSort]=useState("score"); const [minimum,setMinimum]=useState(0); const [chosen,setChosen]=useState<string[]>([]); const [comparison,setComparison]=useState<Comparison|null>(null); const [compareBusy,setCompareBusy]=useState(false);
 const filtered=useMemo(()=>results.filter(x=>x.compatibility_score>=minimum).sort((a,b)=>sort==="score"?b.compatibility_score-a.compatibility_score:a.name.localeCompare(b.name)),[results,sort,minimum]);
 async function search(e?:React.FormEvent){e?.preventDefault();if(query.trim().length<2)return;setBusy(true);setError("");setResults([]);setChosen([]);setComparison(null);try{const r=await fetch(API+"/api/datasets/search",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({query,providers:selected,limit:40})});if(!r.ok)throw new Error("Search request failed ("+r.status+"). Check that the backend is running.");const data=await r.json();const rows=Array.isArray(data.results)?data.results.map(normalizeDataset):[];setResults(rows);setStatuses(data.providers||{});if(!rows.length)setError("No matching records were returned. Check provider status below or try a broader description.");}catch(err){setError(err instanceof Error?err.message:"Unable to search datasets.");}finally{setBusy(false);}}
 function toggle(p:string){setSelected(s=>s.includes(p)?s.filter(x=>x!==p):[...s,p]);}
 async function compareSelected(){setCompareBusy(true);setError("");try{const selectedRows=results.filter(x=>chosen.includes(x.id));const r=await fetch(API+"/api/datasets/compare",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({dataset_ids:chosen,datasets:selectedRows})});if(!r.ok)throw new Error("Comparison failed ("+r.status+").");setComparison(await r.json());}catch(err){setError(err instanceof Error?err.message:"Comparison failed.");}finally{setCompareBusy(false);}}
 return <main className="shell">
  <header className="topbar"><a className="brand" href="#"><span className="brand-icon"><Database size={19}/></span> Dataset<span className="brand-accent">Negotiator</span></a><span className="top-status"><span className="pulse"/> Three trusted sources</span></header>
  <section className="hero"><div className="eyebrow"><Sparkles size={14}/> AI-POWERED DATA DISCOVERY</div><h1>Find the right data for<br/><span>what you're building.</span></h1><p>Describe your ML task. Compare real datasets from trusted repositories.</p>
   <form className="search-panel" onSubmit={search}><textarea value={query} onChange={e=>setQuery(e.target.value)} placeholder="e.g. I want to build a model to predict diabetes using patient health data..." rows={2}/><div className="search-bottom"><span className="hint">Natural language · ML project description</span><button disabled={busy||query.trim().length<2}>{busy?<LoaderCircle className="spin" size={17}/>:<Search size={17}/>} {busy?"Searching":"Find datasets"}</button></div></form>
   <div className="source-row"><span className="source-label">SEARCH SOURCES</span>{providers.map(p=><label className="source-check" key={p}><input type="checkbox" checked={selected.includes(p)} onChange={()=>toggle(p)}/><span className="checkmark"/>{labels[p]}</label>)}</div>
  </section>
  {busy&&<div className="loading"><LoaderCircle className="spin" size={20}/> Searching selected repositories independently…</div>}
  {error&&<div className="error"><AlertCircle size={18}/>{error}</div>}
  {Object.keys(statuses).length>0&&<section className="provider-status"><div className="section-kicker">PROVIDER HEALTH</div>{providers.map(p=>{const s=statuses[p];return <div className="status-item" key={p}><span className={"status-dot "+(s?.status==="ok"?"good":s?.status==="partial"?"warn":"bad")}/><b>{labels[p]}</b><span>{s?.status==="not_selected"?"Not selected":s?.status||"Unknown"}</span><small>{s?.count??0} records</small></div>})}</section>}
  {results.length>0&&<section className="results"><div className="results-head"><div><div className="section-kicker">DISCOVERY RESULTS</div><h2>{filtered.length} datasets <span>matched</span></h2></div><div className="filters"><label><SlidersHorizontal size={15}/><select value={minimum} onChange={e=>setMinimum(Number(e.target.value))}><option value={0}>Any score</option><option value={40}>40+ score</option><option value={60}>60+ score</option><option value={80}>80+ score</option></select></label><select value={sort} onChange={e=>setSort(e.target.value)}><option value="score">Best match</option><option value="name">Name A–Z</option></select></div></div>
  <div className="cards">{filtered.map(d=><article className="dataset-card" key={d.id}><div className="card-top"><span className={"provider-tag "+d.provider.toLowerCase().replace(" ","-")}>{d.provider}</span><span className="score"><strong>{Math.round(d.compatibility_score)}</strong><small>/100</small></span></div><h3>{d.name}</h3><p className="description">{d.description||"Description not provided by repository."}</p><div className="meta-grid"><div><small>INSTANCES</small><b>{d.instances??"Not provided"}</b></div><div><small>FEATURES</small><b>{d.features_count??d.features?.length??"Not provided"}</b></div><div><small>TARGET</small><b>{d.target||"Not provided"}</b></div><div><small>LICENSE</small><b>{d.license||"Not provided"}</b></div></div>
  {d.features?.length>0&&<div className="features"><small>FEATURES</small><p>{d.features.slice(0,7).join(" · ")}{d.features.length>7?" …":""}</p></div>}
  <div className="score-breakdown">{Object.entries(d.scores||{}).map(([k,v])=><div key={k}><span>{k.replace(/_/g," ")}</span><b>{v}</b></div>)}</div><p className="explanation">{d.explanation}</p><div className="card-actions"><label className="compare-check"><input type="checkbox" checked={chosen.includes(d.id)} onChange={e=>setChosen(c=>e.target.checked?[...c,d.id]:c.filter(x=>x!==d.id))}/> Compare</label>{d.url&&<a href={d.url} target="_blank" rel="noreferrer">Open dataset <ArrowUpRight size={15}/></a>}</div></article>)}</div></section>}
  {chosen.length>=2&&<div className="compare-bar"><GitCompareArrows size={18}/>{chosen.length} datasets selected for comparison <button disabled={compareBusy} onClick={compareSelected}>{compareBusy?"Comparing…":"Compare selected"}</button></div>}
  {comparison&&<section className="comparison"><div className="comparison-head"><div><div className="section-kicker">SIDE-BY-SIDE COMPARISON</div><h2>Dataset comparison</h2></div><button type="button" onClick={()=>setComparison(null)}>Close</button></div><div className="table-wrap"><table><thead><tr><th>Property</th>{comparison.datasets.map((d,i)=><th key={`${d.name}-${i}`}>{d.name}</th>)}</tr></thead><tbody>{comparison.fields.map(field=><tr key={field}><td>{comparisonLabels[field]}</td>{comparison.datasets.map((d,i)=><td key={`${field}-${i}`}>{comparisonValue(field,d[field])}</td>)}</tr>)}</tbody></table></div></section>}
  <footer><span>AI Dataset Negotiator</span><span>Metadata is supplied by upstream repositories; unavailable fields are not inferred.</span></footer>
 </main>
}
export default App;