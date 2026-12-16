import adapter from '@sveltejs/adapter-static';
export default {kit:{adapter:adapter({fallback:'index.html',...(process.env.ARK_LIVE_BUILD?{pages:process.env.ARK_BUILD_DIR||'live-build',assets:process.env.ARK_BUILD_DIR||'live-build'}:process.env.ARK_OBSERVER_BUILD?{pages:'observer-build',assets:'observer-build'}:{})}), paths:{relative:true}}};
