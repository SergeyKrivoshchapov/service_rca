import http from 'k6/http';
import exec from 'k6/execution';
const rates = JSON.parse(__ENV.RATES || '{"browse":8,"ad":3,"recommend":3,"order":3,"ship":2,"cart":2,"image":2,"currency":2,"agent":1,"chatbot":2,"mcp":2}');
const urls = JSON.parse(__ENV.URLS || '{}');
const scenarios = {};
for (const [k, rate] of Object.entries(rates)) {
  scenarios[k] = {executor:'constant-arrival-rate', rate, timeUnit:'1s',duration:__ENV.DURATION || '6h',preAllocatedVUs:rate*(k==='order'?8:4)+2, maxVUs:rate*(k==='order'?10:6)+4, gracefulStop:'6s'};
}
export const options = {scenarios, discardResponseBodies:true,maxRedirects:0, systemTags:['name','scenario','status','error_code','method']};
const products = ['0PUK6V6EV0','1YMWWN1N4O','2ZYFJ3GM2N','66VCHSJNUP','6E92ZMYYFZ','9SIQT8TOJO','L9ECAV7KIM','LS4PSXUNUM','OLJCESPC7Z','HQTGWGPNH4'];
const address = {streetAddress:'1 Demo St',city:'Seattle',state:'WA',country:'United States',zipCode:'98101'};
export default function () {
  const name=exec.scenario.name, i=exec.scenario.iterationInTest;
  const product=products[i%products.length], item={productId:product,quantity:1};
  const userId='rca-demo-'+__VU+'-'+(i%1000);
  function call(path, body=null, label=name) {
    const base=urls[name] || urls.store || 'http://frontend-proxy:8080';
    const headers={'Content-Type':'application/json','Accept':name==='mcp'?'application/json, text/event-stream':'application/json, */*'};
    return http.request(body?'POST':'GET',base+path,body?JSON.stringify(body):null,{timeout:'4s',headers,tags:{name:label}});
  }
  switch(name) {
    case 'browse': call(i%2?'/api/products/'+product:'/api/products');break;
    case 'ad': call('/api/data?contextKeys=books');break;
    case 'recommend': call('/api/recommendations?productIds='+product);break;
    case 'cart': call('/api/cart?userId='+userId);break;
    case 'ship': call('/api/shipping?currencyCode=USD&itemList='+encodeURIComponent(JSON.stringify([item]))+'&address='+encodeURIComponent(JSON.stringify(address)));break;
    case 'currency': call('/api/currency');break;
    case 'image': call('/images/products/RoofBinoculars.jpg');break;
    case 'order':
      const add=call('/api/cart',{userId,item},'add');
      if(add.status>=200 && add.status<300) call('/api/checkout?currencyCode=USD',{userId,userCurrency:'USD',email:'demo@example.com',address,creditCard:{creditCardNumber:'4111111111111111',creditCardExpirationMonth:12,creditCardExpirationYear:2039,creditCardCvv:123}});
      break;
    case 'agent': call('/prompt',{message:'Show all available products in the store.'});break;
    case 'chatbot': call('/');break;
    case 'mcp': call('/mcp',{jsonrpc:'2.0',id:i+1,method:'initialize',params:{protocolVersion:'2025-03-26',capabilities:{},clientInfo:{name:'demo',version:'1'}}});break;
  }
}
