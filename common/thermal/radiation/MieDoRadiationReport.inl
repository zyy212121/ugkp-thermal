void reportRadiationSolve(const ugkp::gpu::RadiationResult& output){
    if(output.sourceIterations){OStringStream audit;audit.precision(17);
        audit<<"DOM_REPORT sourceIterations="<<output.sourceIterations
            <<" sourceStop="<<output.sourceStop<<" sourceConverged="<<output.sourceConverged<<" sourceResidual="<<output.maximumRelativeChange
            <<" sourceTarget="<<output.sourceResidualTarget
            <<" materialResidual="<<output.materialRelativeResidual<<" materialTarget="<<output.materialResidualTarget
            <<" transportResidual="<<output.transportRelativeResidual<<" transportTarget="<<output.transportResidualTarget
            <<" linearSolves="<<Foam::string(std::to_string(output.linearSolves))
            <<" totalLinearIterations="<<Foam::string(std::to_string(output.totalLinearIterations))
            <<" lastLinearIterations="<<output.lastLinearIterations<<" lastLinearStopReason="<<output.lastLinearStopReason
            <<" lastLinearConverged="<<output.lastLinearConverged<<" lastLinearResidual="<<output.lastLinearResidual;
        Info<<audit.str()<<nl;
    }
}
