            const auto normalImpulse = (1 + restitution)*un;
            s.puxOld[i] = vxStep - normalImpulse*nx;
            s.puyOld[i] = vyStep - normalImpulse*ny;
            s.puzOld[i] = vzStep - normalImpulse*nz;
            if (contactMaximumArea == 0)
            {
                vxStep = s.pux[i] = s.puxOld[i];
                vyStep = s.puy[i] = s.puyOld[i];
                vzStep = s.puz[i] = s.puzOld[i];
                continue;
            }
            s.pux[i] = 0;
            s.puy[i] = 0;
            s.puz[i] = 0;
