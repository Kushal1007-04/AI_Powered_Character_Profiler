import React, { useState } from 'react';
import Landing from './Landing';
import CharacterProfiler from './CharacterProfiler';

function App() {
  const [started, setStarted] = useState(false);

  return (
    <>
      {started ? (
        <CharacterProfiler />
      ) : (
        <Landing onStart={() => setStarted(true)} />
      )}
    </>
  );
}

export default App;
