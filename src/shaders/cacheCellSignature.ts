// Diagnostic A/B selection is read when pipelines are generated. The filter
// can only reject a cell that has no matching triangle/object identity.
let enabled = true;
export function setCacheCellSignatures(value: boolean) {
  if (import.meta.env.DEV) enabled = value;
}
export const cacheCellSignaturesEnabled = () => !import.meta.env.DEV || enabled;

/** The upper byte is conservative: zero means unknown, never empty. */
export const cacheCellSignatureWGSL = /* wgsl */ `
  fn cacheSignatureHash(value:u32)->u32{
    var x=value;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
  }
  fn cacheTriangleBit(face:u32,object:u32)->u32{
    return 1u<<(cacheSignatureHash(face^cacheSignatureHash(object^0x68bc21ebu))&7u);
  }
  fn cacheSignatureAllows(packed:u32,triangleBit:u32)->bool{
    let signature=packed>>24u;return signature==0u||(signature&triangleBit)!=0u;
  }
  fn cacheCountFromPacked(packed:u32)->u32{return (packed&255u)+((packed>>8u)&255u)+((packed>>16u)&255u);}
  fn cacheSignaturePack(packed:u32,signature:u32)->u32{return (packed&0xffffffu)|(signature<<24u);}
`;
