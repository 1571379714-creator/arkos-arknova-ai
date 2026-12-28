declare module 'node:path' {
  const path: {
    posix: {
      normalize(p: string): string;
    };
  };
  export default path;
}
