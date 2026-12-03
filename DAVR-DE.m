function [gbest,gbestval, gen_count,RecordT,history,cost1] = PaDE_pet_func_modify_gpt_adaption_stagnation1(fhd,D, MaxIt, XRmin, XRmax, varargin)
% Generation-based PaDE-pet adapted for offline UAV path planning.
% The stopping rule and all progress-dependent schedules use generations.
% The objective is supplied by the caller; for UAV experiments it should map
% encoded vector -> change_to_position -> MyCost.
% Parameter Adaptive Learning Mechanism DE (palm-DE) 
% F = 0.5, CR = 0.5, numst = D; 
%%
    fid = varargin{1};
    runid = varargin{2};
    out_dir = '';
    if numel(varargin) >= 3
        out_dir = varargin{3};
    end
    save_interval = 1;
    if numel(varargin) >= 4 && ~isempty(varargin{4})
        save_interval = max(1, floor(varargin{4}));
    end
    % Optional fifth argument selects the ablation variant.  Keeping it
    % optional preserves every existing call to this function.
    ablationMode = 'FULL';
    if numel(varargin) >= 5 && ~isempty(varargin{5})
        ablationMode = upper(strtrim(char(varargin{5})));
    end
    validAblationModes = {'FULL','V1','V2','V3'};
    if ~any(strcmp(ablationMode,validAblationModes))
        error('Unknown ablation mode "%s". Use FULL, V1, V2, or V3.', ...
            ablationMode);
    end
    enableDiversityRecovery = ~strcmp(ablationMode,'V1');
    enableTwoStageSearch = ~strcmp(ablationMode,'V2');
    enableCollaborativeWeight = ~strcmp(ablationMode,'V3');
    MaxIt = max(1, floor(MaxIt));

    WriteFlag = true;
    fout = -1;
    if WriteFlag
        if strcmp(ablationMode,'FULL')
            modeTag = 'PaDE_pet';
        else
            modeTag = ['PaDE_pet_',ablationMode];
        end
        name = [modeTag,'_fid_',num2str(fid),'_',num2str(D),'D_',num2str(runid),'.dat'];
        if ~isempty(out_dir)
            if ~exist(out_dir, 'dir')
                mkdir(out_dir);
            end
            name = fullfile(out_dir, name);
        end
        fout = fopen(name,'w');
        if fout < 0
            error('Could not open output file: %s', name);
        end
    end

    % Do not reset RNG here. PaDE_pet_main.m sets rng() for each run.
    tic;
    ps_ini = round(25*log(D)*sqrt(D));
    ps_min = 4;
    ps = ps_ini;
    
    if isscalar(XRmin)
        Rmin = repmat(XRmin,1,D);
    else
        Rmin = reshape(XRmin,1,[]);
    end
    if isscalar(XRmax)
        Rmax = repmat(XRmax,1,D);
    else
        Rmax = reshape(XRmax,1,[]);
    end
    if numel(Rmin) ~= D || numel(Rmax) ~= D
        error('Bounds must be scalar or contain exactly D=%d elements.', D);
    end
    if any(Rmin >= Rmax)
        error('Every lower bound must be smaller than its upper bound.');
    end
    VRmin = repmat(Rmin,ps,1);
    VRmax = repmat(Rmax,ps,1);
    
    %initialize;
    pos = VRmin + (VRmax-VRmin).*rand(ps,D);
    [eval,evalCost1] = feval(fhd,pos',fid);
    eval = reshape(eval,1,[]);
    if size(evalCost1,1) ~= ps
        error('Objective cost1 must contain one row per evaluated particle.');
    end
    fitcount = ps;  % Diagnostic only; it does NOT control termination.
    pbest = pos; 
    pbestval = eval;
    pbestCost1 = evalCost1;
    histBest = pbest;
    histBestVal = pbestval;
    histBestLabel = false(ps,D);
    histBestImprove = zeros(ps,1);
    histSecondBest = pbest;
    histSecondBestVal = inf(ps,1);
    histSecondBestLabel = false(ps,D);
    histSecondBestImprove = zeros(ps,1);
    histThirdBest = pbest;
    histThirdBestVal = inf(ps,1);
    histThirdBestLabel = false(ps,D);
    histThirdBestImprove = zeros(ps,1);
    [gbestval,gbestid] = min(pbestval);
    gbest = pos(gbestid,:);
    history = [0, gbestval];
    if WriteFlag
        fprintf(fout,'%d\t%.15f\n',0,gbestval);
    end
    
    MemNum = 8;
    F = 0.5.*ones(MemNum,1);
    CR = 0.6.*ones(MemNum,1);
    IndexMemF = 1;
    IndexMemCR = 1; 
    
    Archfactor = 2.0;
    pStart = 0.2;
    pEnd = 0.11;
    pCurr = pStart;

    decayA = [];
    T0 = 1.0;
    decayRate = T0/70;
    pivotGen = (2/3) * MaxIt;
    pivotPS = max(ps_min, round((1/3) * ps_ini));
    H = 0.6 * MaxIt;  % Early-F stage occupies the first 60% of generations.
    A = [];
    successA = [];
    successAImprove = [];
    successAF = [];
    potentialA = [];
    potentialAVal = [];
    potentialAId = [];
    particleId = (1:ps)';
    histClusterSampleRatio = 0.4;
    histClusterEpsilon = 0.5;
    gen = 1;

    counter = zeros(ps,1);
    numG = 2*D;
    volumeEps = eps;
    searchRange = max(volumeEps,Rmax-Rmin);
    logVLimRaw = sum(log(searchRange));
    VLim = stableLogOnePlusExp(logVLimRaw);
    initialDimRange = max(pbest,[],1) - min(pbest,[],1);
    initialLogVPopRaw = sum(log(max(volumeEps,initialDimRange)));
    initialVPopHat = stableLogOnePlusExp(initialLogVPopRaw);
    if VLim > 0
        initialRDI = sqrt(initialVPopHat/VLim);
    else
        initialRDI = 0;
    end
    % RDI diagnostic available here if needed.
    while gen <= MaxIt
        %Distance = pdist2(gbest,pbest);
        [~,indexSel] = sort(pbestval);
        pNP = max(round(pCurr*ps),2);
        lenSel = max(ceil(pNP*rand(1,ps)),1);
        pbestIndex = zeros(ps,1);        
        for idx = 1:ps
            pbestIndex(idx) = indexSel(lenSel(idx));
        end
        pbestB = pos(pbestIndex,:);
       if gen>1
            pruneIdx = indexSel(ps+1:length(indexSel))';
            if ~isempty(pruneIdx)
                pruneDimRange = max(pbest,[],1) - min(pbest,[],1);
                pruneLogVPopRaw = sum(log(max(volumeEps,pruneDimRange)));
                pruneVPopHat = stableLogOnePlusExp(pruneLogVPopRaw);
                if VLim > 0
                    pruneRDI = sqrt(pruneVPopHat/VLim);
                else
                    pruneRDI = 0;
                end
                if enableDiversityRecovery && pruneRDI > 0.4
                    prunePbestVal = pbestval(pruneIdx);
                    prunePbestVal = prunePbestVal(:);
                    pruneHistBestVal = histBestVal(pruneIdx);
                    pruneHistBestVal = pruneHistBestVal(:);
                    pruneHistSecondVal = histSecondBestVal(pruneIdx);
                    pruneHistSecondVal = pruneHistSecondVal(:);
                    potentialMask = isfinite(pruneHistSecondVal) & ...
                        prunePbestVal > pruneHistBestVal & ...
                        prunePbestVal < pruneHistSecondVal;
                    potentialIdx = pruneIdx(potentialMask);
                    potentialVal = prunePbestVal(potentialMask);
                    potentialId = particleId(potentialIdx);
                    for potK = 1:numel(potentialIdx)
                        oldPotentialIdx = find(potentialAId == potentialId(potK),1);
                        if isempty(oldPotentialIdx)
                            potentialA = [potentialA;pbest(potentialIdx(potK),:)];
                            potentialAVal = [potentialAVal;potentialVal(potK)];
                            potentialAId = [potentialAId;potentialId(potK)];
                        elseif potentialVal(potK) < potentialAVal(oldPotentialIdx)
                            potentialA(oldPotentialIdx,:) = pbest(potentialIdx(potK),:);
                            potentialAVal(oldPotentialIdx) = potentialVal(potK);
                        end
                    end
                end
            end
            pbest(pruneIdx,:) = [];
            pos = pbest;
            pbestval(pruneIdx) = [];
            pbestCost1(pruneIdx,:) = [];
            counter(pruneIdx) = [];
            particleId(pruneIdx) = [];
            histBest(pruneIdx,:) = [];
            histBestVal(pruneIdx) = [];
            histBestLabel(pruneIdx,:) = [];
            histBestImprove(pruneIdx) = [];
            histSecondBest(pruneIdx,:) = [];
            histSecondBestVal(pruneIdx) = [];
            histSecondBestLabel(pruneIdx,:) = [];
            histSecondBestImprove(pruneIdx) = [];
            histThirdBest(pruneIdx,:) = [];
            histThirdBestVal(pruneIdx) = [];
            histThirdBestLabel(pruneIdx,:) = [];
            histThirdBestImprove(pruneIdx) = [];
            VRmax = VRmax((1:ps)',:);
            VRmin = VRmin((1:ps)',:);
            if size(A,1)>round(Archfactor*ps)
                A = A(1:round(Archfactor*ps),:);
                decayA = decayA(1:round(Archfactor*ps),:);
            end
        end
        rndBase = randperm(ps)';        
        psExt = ps + size(A,1);
        rndSeq1 = ceil(rand(ps,1)*psExt);
        for ii = 1:ps
            while rndBase(ii)==ii
                rndBase(ii)=ceil(rand()*ps);
            end
            while rndSeq1(ii)==rndBase(ii) || rndSeq1(ii)==ii
                rndSeq1(ii) = ceil(rand()*psExt);
            end
        end
        posx = [pos;A];
        posr = pos(rndBase,:);
        posxr = posx(rndSeq1,:);
        posxr1 = posx(rndSeq1,:);
        posxr12 = posx(rndSeq1,:);
      
        indexF = ceil(MemNum*rand(ps,1));
        indexCR = ceil(MemNum*rand(ps,1));
        MuF = F(indexF);
        MuCR = CR(indexCR);
        
        ALLF = exp(-F);
        ttF = exp(-MuF) ./ sum(ALLF(:));

        % V2 uses the same late-stage F/CR rule throughout the run.
        earlyFStage = enableTwoStageSearch && gen < H;
        if earlyFStage
            % Early stage F: exppdf(mu) + 0.1*sin(2*pi*(rand-0.8)).
            % ColF = min(exppdf(MuF),0.6); %+ 0.09*cos(pi*(rand(ps,1)-0.5));
            % ColF = exppdf(MuF)+ 0.05*cos(pi*(rand(ps,1)-0.5));
            % ColF = lappdf(MuF, 0.1, 0.9) + 0.1*sin(2*pi*(rand(ps,1)-0.8));
            % ColF = randLaplace(MuF,0.3) + 0.2*tan(2*pi*(rand-0.4));
            % ColF = exp(-abs(MuF));
            ttF1=-MuF ./ sum(-F(:));
            % ColF = min(exp(ttF+1)+ 0.1*atan((rand(ps,1)-0.5)),0.5);% mean_fitness=1.6302e+03
            % ColF = min(exp(ttF+1)+ 0.9*asin((rand(ps,1)-0.8)),0.5);% mean_fitness=1.6361e+03
            % ColF = min(exp(ttF+1)+ 0.1*sinh(pi*(rand(ps,1)-0.8)), 0.5); %mean_fitness=1.6310e+03
            % ColF = min(exp(1+ttF) + 0.3*cos(pi*(rand(ps,1)-0.8)) + 0.3*sin(pi*(rand(ps,1)-0.8)), 0.5);
            % ColF = min(exp(1+ttF)+ 0.25*tanh((rand(ps,1)-0.8)), 0.5);
            % ColF = min(exp(1+ttF) + 0.9*cosh(rand(ps,1)-0.5) + 0.1*sinh(rand(ps,1)-0.5), 0.5);
            % ColF = min(exp(ttF-2)+ 0.65*sinh(2*(rand(ps,1))), 0.5);
            % ColF = min(exp(-ttF-4)+ 0.55*tanh(2*(rand(ps,1))), 0.5);
            % ColF = min(exp(-ttF-0.9)+ 0.65*tanh(2*(rand(ps,1))), 0.55);
            % ColF = max(min(exp(0.1-MuF)- 0.65*tanh(2*(rand(ps,1))-0.8), 0.65),0.55);
            % ColF = 0.5+0.1*rand(ps,1);
            % ColF = max(min(exp(0.05-MuF)- 0.1*sin(2*(pi*rand(ps,1))-0.8), 0.65),0.55);
            % ColF = max(min(exp(0.01-MuF)- 0.01*sin(2*(pi*rand(ps,1))-0.8), 0.7),0.55);
            ColF = min(exp(2-0.95*MuF)+ 0.65*tanh(2*(rand(ps,1))), 0.55);

            % ColF = randCauchy(ttF,0.1);
        else
            ColF = randCauchy(MuF,0.1);
            % ColF = randCauchy(0.9*ones(ps,1),0.1);
        end
        ColCR = MuCR + 0.1.*randn(size(MuCR));
        for ii = 1:ps
            while ColF(ii)<=0
                if earlyFStage
                    % ColF(ii) = normrnd(MuF(ii),0.3) + 0.1*sin(pi*(rand-0.8));
                    ColF(ii) = randCauchy(MuF(ii),0.1);

                else
                    ColF(ii) = randCauchy(0.9,0.1);
                end
            end 
            if ColF(ii)>1
                ColF(ii) = 1;
            end
            if MuCR(ii)==-1
                ColCR(ii) = 0;
            else
                ColCR(ii) = MuCR(ii) + 0.1*randn();
            end
            if ColCR(ii)<0
                ColCR(ii)=0;
            end
            if ColCR(ii)>1
                ColCR(ii) = 1;
            end
        end
        % [~,currentRankOrder] = sort(pbestval);
        % eliteCount = min(max(round(0.5*ps),2),ps);
        % eliteIdx = currentRankOrder(1:eliteCount);
        % fitBestNow = pbestval(currentRankOrder(1));
        % fitWorstNow = pbestval(currentRankOrder(end));
        % fitRangeNow = fitWorstNow - fitBestNow;
        % if fitRangeNow > 0
        %     tau = fitcount/nfe_max;
        %     IS = abs(mean(pbestval) - pbestval(eliteIdx))./fitRangeNow;
        %     eliteF = (1-tau/2) .* (2/sqrt(3)) .* pi^(-1/4) .* ...
        %         (1 - 2.5*tau.*IS.^2) .* exp(-((2.5*tau.*IS).^2)./2);
        %     ColF(eliteIdx) = eliteF(:);
        % end

        if earlyFStage
            ColCR = max(0.6 ,ColCR);
        else
            % ColCR = (MuCR,1);
            ColCR = min(1,max(0,ColCR));
        end
        FMat = repmat(ColF,1,D);
        vdiff =FMat.*(pbestB-pbest+posr-posxr);  
        % vdiff =FMat.*(pbestB-pbest+posxr1-posxr12);
        pos = pbest + vdiff;

        label = rand(ps,D) < repmat(ColCR,1,D);
        for j = 1:ps
            label(j,randi(D)) = true;
        end
        
        pos(~label) = pbest(~label);
        % if ~earlyFStage && any(noCrossMask(:))
        %     noCrossRand = rand(ps,D);
        %     histSecondMask = noCrossMask & noCrossRand <= 0.4;
        %     histBestMask = noCrossMask & noCrossRand > 0.4 & noCrossRand <= 0.7;
        %     validHistSecondMask = repmat(isfinite(histSecondBestVal(:)),1,D);
        %     histSecondMask = histSecondMask & validHistSecondMask;
        %     histSecondNormal = randLaplace(0.9*ones(sum(histSecondMask(:)),1),1);
        %     pos(histSecondMask) = pbest(histSecondMask) + histSecondNormal.*(histSecondBest(histSecondMask)-pbest(histSecondMask));
        %     % histBestNormal = normrnd(0.5,1,sum(histBestMask(:)),1);
        %     histBestNormal = randLaplace(0.9*ones(sum(histBestMask(:)),1),1);
        %     pos(histBestMask) = pbest(histBestMask) + histBestNormal.*(histBest(histBestMask)-pbest(histBestMask));
        % end
        
         pos = ((pos>=VRmin)&(pos<=VRmax)).*pos...
                +(pos<VRmin).*((VRmin+pbest).*rand(ps,D)/2) ...
                +(pos>VRmax).*((VRmax+pbest).*rand(ps,D)/2);
        
        [eval,evalCost1] = feval(fhd,pos',fid);
        eval = reshape(eval,1,[]);
        if size(evalCost1,1) ~= ps
            error('Objective cost1 must contain one row per evaluated particle.');
        end
        fitcount = fitcount + ps;
        bin = (pbestval > eval)';
        udiff = vdiff.*label;
        usucc = udiff(bin==1,:);
        weiFCR = std(usucc,0,2);
        if isempty(weiFCR) || sum(weiFCR) <= 0
            weiFCR = ones(size(weiFCR))./max(numel(weiFCR),1);
        else
            weiFCR = weiFCR/sum(weiFCR);
        end
        
        A = [A;pbest(bin==1,:)];
        lengthAdd = numel(pbest(bin==1));
        decayA = [decayA;zeros(lengthAdd,1)];
        decayA = decayA +decayRate;
        
        if(numel(decayA)>0)
            maxDecayA = max(decayA);
        else
            maxDecayA = 0;
        end
        
        if size(A,1)>round(Archfactor*ps) || maxDecayA >T0
            MergeA = [A,decayA];            
            indexDecay = (decayA>T0);
            MergeA(indexDecay,:) = [];
            len = length(MergeA(:,1));
            if len>round(Archfactor*ps)
                rndSel = randperm(len)';
                rndSel = rndSel(round(Archfactor*ps)+1:len);
                MergeA(rndSel,:) = [];
            end        
            A = MergeA(:,1:D);
            decayA = MergeA(:,D+1);
        end        
        
        succIdx = find(bin==1);
        if ~isempty(succIdx)
            succEval = eval(succIdx);
            succEval = succEval(:);
            succImprove = pbestval(succIdx);
            succImprove = succImprove(:) - succEval;
            successA = [successA;pos(succIdx,:)];
            successAImprove = [successAImprove;succImprove];
            successAF = [successAF;ColF(succIdx)];
            [successAImprove,successOrder] = sort(successAImprove,'descend');
            successA = successA(successOrder,:);
            successAF = successAF(successOrder);
            successKeepNum = min(numel(successAImprove),max(2,ceil(0.6*numel(successAImprove))));
            successA = successA(1:successKeepNum,:);
            successAImprove = successAImprove(1:successKeepNum);
            successAF = successAF(1:successKeepNum);
        end

        oldPbestForHist = pbest;
        oldPbestValForHist = pbestval;
        pbest(bin==1,:) = pos(bin==1,:);
        pbestval(bin==1) = eval(bin==1);
        pbestCost1(bin==1,:) = evalCost1(bin==1,:);
        histUpdateIdx = find(bin==1);
        for histK = 1:numel(histUpdateIdx)
            histI = histUpdateIdx(histK);
            histDimLabel = abs(pos(histI,:)-oldPbestForHist(histI,:)) > 0;
            histImprove = oldPbestValForHist(histI) - eval(histI);
            if eval(histI) < histBestVal(histI)
                histThirdBest(histI,:) = histSecondBest(histI,:);
                histThirdBestVal(histI) = histSecondBestVal(histI);
                histThirdBestLabel(histI,:) = histSecondBestLabel(histI,:);
                histThirdBestImprove(histI) = histSecondBestImprove(histI);
                histSecondBest(histI,:) = histBest(histI,:);
                histSecondBestVal(histI) = histBestVal(histI);
                histSecondBestLabel(histI,:) = histBestLabel(histI,:);
                histSecondBestImprove(histI) = histBestImprove(histI);
                histBest(histI,:) = pos(histI,:);
                histBestVal(histI) = eval(histI);
                histBestLabel(histI,:) = histDimLabel;
                histBestImprove(histI) = histImprove;
            elseif eval(histI) < histSecondBestVal(histI)
                histThirdBest(histI,:) = histSecondBest(histI,:);
                histThirdBestVal(histI) = histSecondBestVal(histI);
                histThirdBestLabel(histI,:) = histSecondBestLabel(histI,:);
                histThirdBestImprove(histI) = histSecondBestImprove(histI);
                histSecondBest(histI,:) = pos(histI,:);
                histSecondBestVal(histI) = eval(histI);
                histSecondBestLabel(histI,:) = histDimLabel;
                histSecondBestImprove(histI) = histImprove;
            elseif eval(histI) < histThirdBestVal(histI)
                histThirdBest(histI,:) = pos(histI,:);
                histThirdBestVal(histI) = eval(histI);
                histThirdBestLabel(histI,:) = histDimLabel;
                histThirdBestImprove(histI) = histImprove;
            end
        end
        
        num_Succ = sum(bin==1);

        if num_Succ > 0
            successMask = bin(:)==1;
            failMask = ~successMask;
            fitDelta = oldPbestValForHist(:) - eval(:);
            successFitImprove = max(fitDelta,0);
            failFitWorsen = max(-fitDelta,0);
            structureWeight = max(0.1,min(0.9,0.9 - 0.1*(gen/MaxIt)));
            if ~enableCollaborativeWeight
                % V3 retains fitness-based learning and removes the
                % dimensional-change contribution from the joint weight.
                structureWeight = 0;
            end

            successMemWeightF = accumarray(indexF(successMask),successFitImprove(successMask),[MemNum,1],@sum,0);
            if sum(successMemWeightF) > 0
                successMemWeightF = successMemWeightF./sum(successMemWeightF);
            end
            failMemWeightF = accumarray(indexF(failMask),failFitWorsen(failMask),[MemNum,1],@sum,0);
            if sum(failMemWeightF) > 0
                failMemWeightF = failMemWeightF./sum(failMemWeightF);
            else
                failMemWeightF = zeros(MemNum,1);
            end
            positiveMemWeightF = successMemWeightF-0.1.*failMemWeightF;
            positiveMemWeightF(positiveMemWeightF<0) = 0;
            if sum(positiveMemWeightF) > 0
                positiveMemWeightF = positiveMemWeightF./sum(positiveMemWeightF);
                replaceMemF = IndexMemF;
                positiveSuccessIdxF = find(successMask & positiveMemWeightF(indexF)>0);
                positiveParamWeightF = buildParamWeightFromMem(indexF,positiveSuccessIdxF,positiveMemWeightF,udiff,MemNum,structureWeight);
                if sum(positiveParamWeightF) > 0
                    UpdateF = ColF(positiveSuccessIdxF);
                    newF = (positiveParamWeightF'*(UpdateF.^2))/(positiveParamWeightF'*UpdateF);
                    F(replaceMemF) = 0*F(replaceMemF) + 1.0*newF;
                    IndexMemF = replaceMemF + 1;
                    if IndexMemF > MemNum
                        IndexMemF = 1;
                    end
                end
            end

            successMemWeightCR = accumarray(indexCR(successMask),successFitImprove(successMask),[MemNum,1],@sum,0);
            if sum(successMemWeightCR) > 0
                successMemWeightCR = successMemWeightCR./sum(successMemWeightCR);
            end
            failMemWeightCR = accumarray(indexCR(failMask),failFitWorsen(failMask),[MemNum,1],@sum,0);
            if sum(failMemWeightCR) > 0
                failMemWeightCR = failMemWeightCR./sum(failMemWeightCR);
            else
                failMemWeightCR = zeros(MemNum,1);
            end
            positiveMemWeightCR = successMemWeightCR-0.1.*failMemWeightCR;
            positiveMemWeightCR(positiveMemWeightCR<0) = 0;
            if sum(positiveMemWeightCR) > 0
                positiveMemWeightCR = positiveMemWeightCR./sum(positiveMemWeightCR);
                replaceMemCR = IndexMemCR;
                positiveSuccessIdxCR = find(successMask & positiveMemWeightCR(indexCR)>0);
                positiveParamWeightCR = buildParamWeightFromMem(indexCR,positiveSuccessIdxCR,positiveMemWeightCR,udiff,MemNum,structureWeight);
                if sum(positiveParamWeightCR) > 0
                    UpdateCR = ColCR(positiveSuccessIdxCR);
                    if max(UpdateCR) == 0 || CR(replaceMemCR) == -1
                        CR(replaceMemCR) = -1;
                    else
                        newCR = (positiveParamWeightCR'*(UpdateCR.^2))/(positiveParamWeightCR'*UpdateCR);
                        CR(replaceMemCR) = 0*CR(replaceMemCR) + 1.0*newCR;
                    end
                    IndexMemCR = replaceMemCR + 1;
                    if IndexMemCR > MemNum
                        IndexMemCR = 1;
                    end
                end
            end
        end

        [gbestval,gbestid] = min(pbestval);
        gbest = pbest(gbestid,:);
        pos = pbest;
        
       %% restart mechanism
        for ii = 1:ps
            if bin(ii) == 0
                counter(ii) = counter(ii) + 1;
            else
                counter(ii) = 0;
            end
        end 
        dimRange = max(pbest,[],1) - min(pbest,[],1);
        logVPopRaw = sum(log(max(volumeEps,dimRange)));
        VPopHat = stableLogOnePlusExp(logVPopRaw);
        if VLim > 0
            RDI = sqrt(VPopHat/VLim);
        else
            RDI = 0;
        end
        % RDI diagnostic available here if needed.
        if enableDiversityRecovery && RDI < 0.1  % disp(0);
            stagnantIdx = find(counter(:)>=numG & (1:ps)'~=gbestid);
            [~,restartRankOrder] = sort(pbestval,'ascend');
            worst30Mask = false(ps,1);
            worstStart = max(1,floor(0.9*ps)+1);
            worst30Mask(restartRankOrder(worstStart:end)) = true;
            xbest1 = pbest(restartRankOrder(1),:);
            if ps >= 2
                xbest2 = pbest(restartRankOrder(2),:);
            else
                xbest2 = xbest1;
            end
            validHistSecond = isfinite(histSecondBestVal(:));
            validHistThird = isfinite(histThirdBestVal(:));
            if any(validHistSecond)
                secondPool = histSecondBest(validHistSecond,:);
                secondPoolVal = histSecondBestVal(validHistSecond);
                [~,secondBestOrder] = sort(secondPoolVal,'ascend');
                histSecondTop1 = secondPool(secondBestOrder(1),:);
                if numel(secondBestOrder) >= 2
                    histSecondTop2 = secondPool(secondBestOrder(2),:);
                else
                    histSecondTop2 = histSecondTop1;
                end
            else
                histSecondTop1 = xbest1;
                histSecondTop2 = xbest2;
            end
            if any(validHistThird)
                thirdPool = histThirdBest(validHistThird,:);
                thirdPoolVal = histThirdBestVal(validHistThird);
                [~,thirdBestOrder] = sort(thirdPoolVal,'ascend');
                histThirdTop1 = thirdPool(thirdBestOrder(1),:);
                if numel(thirdBestOrder) >= 2
                    histThirdTop2 = thirdPool(thirdBestOrder(2),:);
                else
                    histThirdTop2 = histThirdTop1;
                end
            else
                histThirdTop1 = xbest1;
                histThirdTop2 = xbest2;
            end

            restartCandidateIdx = [];
            if ~isempty(potentialA)
                for stagK = 1:numel(stagnantIdx)
                    i = stagnantIdx(stagK);
                    if counter(i)>=numG && i~=gbestid
                        restartCandidateIdx = [restartCandidateIdx;i];
                    end
                end
            end
            if ~isempty(restartCandidateIdx)
                restartRDIThreshold = 0.6;
                restartRDI = -inf;
                while restartRDI <= restartRDIThreshold
                    restartCandidate = zeros(numel(restartCandidateIdx),D);
                    for restartK = 1:numel(restartCandidateIdx)
                        i = restartCandidateIdx(restartK);
                        if worst30Mask(i)
                            potentialCandidateIdx = 1:size(potentialA,1);
                            xr1 = potentialA(potentialCandidateIdx(randi(numel(potentialCandidateIdx))),:);
                            xr2 = potentialA(potentialCandidateIdx(randi(numel(potentialCandidateIdx))),:);
                            xr3 = potentialA(potentialCandidateIdx(randi(numel(potentialCandidateIdx))),:);
                            xr4 = potentialA(potentialCandidateIdx(randi(numel(potentialCandidateIdx))),:);
                            xr5 = potentialA(potentialCandidateIdx(randi(numel(potentialCandidateIdx))),:);
                            % candidate = xr1 + (0.13+rand(1,D)*0.21).*(xr1-xr3) ;%+(0.13+rand(1,D)*0.2).*(xr1-xr5);
                            candidate = xr1 +randCauchy(xr1,0.1).*(xr1-xr3) +randCauchy(xr1,0.1).*(xr1-xr5);
                        else
                            candidate = xbest1;
                            phi = tan(randn(1,D));
                            candidate = candidate + phi.*candidate;
                        end
                        restartCandidate(restartK,:) = min(max(candidate,VRmin(i,:)),VRmax(i,:));
                    end
                    restartPbest = pbest;
                    restartPbest(restartCandidateIdx,:) = restartCandidate;
                    restartDimRange = max(restartPbest,[],1) - min(restartPbest,[],1);
                    restartLogVPopRaw = sum(log(max(volumeEps,restartDimRange)));
                    restartVPopHat = stableLogOnePlusExp(restartLogVPopRaw);
                    if VLim > 0
                        restartRDI = sqrt(restartVPopHat/VLim);
                    else
                        restartRDI = 0;
                    end
                end
                % Ratio-based greedy restart: for the positive UAV cost,
                % accept a candidate only when candidate/original < 1.
                % Fall back to direct comparison for zero/negative values so
                % that the rule remains valid for a general minimization task.
                [restartEval,restartCost1] = feval(fhd,restartCandidate',fid);
                restartEval = restartEval(:);
                if size(restartCost1,1) ~= numel(restartCandidateIdx)
                    error('Objective cost1 must contain one row per evaluated particle.');
                end
                restartOldEval = pbestval(restartCandidateIdx);
                restartFitnessRatio = inf(size(restartEval));
                positiveOldEval = isfinite(restartOldEval) & restartOldEval > 0;
                restartFitnessRatio(positiveOldEval) = ...
                    restartEval(positiveOldEval)./restartOldEval(positiveOldEval);
                restartImproved = isfinite(restartEval) & ...
                    ((positiveOldEval & restartFitnessRatio < 1) | ...
                    (~positiveOldEval & restartEval < restartOldEval));
                improvedIdx = restartCandidateIdx(restartImproved);
                pbest(improvedIdx,:) = restartCandidate(restartImproved,:);
                pbestval(improvedIdx) = restartEval(restartImproved);
                pbestCost1(improvedIdx,:) = restartCost1(restartImproved,:);
                pos = pbest;
                counter(improvedIdx)=0;

                % Make an accepted restart improvement visible immediately
                % to this generation's convergence record.
                [gbestval,gbestid] = min(pbestval);
                gbest = pbest(gbestid,:);
            end
        end
        %% End restart
        % Generation-based convergence record (raw UAV path cost).
        if mod(gen,save_interval) == 0 || gen == MaxIt
            history = [history; gen, gbestval]; %#ok<AGROW>
            if WriteFlag
                fprintf(fout,'%d\t%.15f\n',gen,gbestval);
            end
        end

        % Preserve the original two-stage population reduction shape, but
        % use generation progress instead of function-evaluation progress.
        if ~enableTwoStageSearch
            % V2 removes the two-stage population schedule as well and
            % uses one linear reduction over the complete run.
            ps = round(ps_ini + (ps_min-ps_ini) * (gen/MaxIt));
        elseif gen < pivotGen
            ps = ceil((pivotPS-ps_ini)/(pivotGen^2) * (gen^2) + ps_ini);
        else
            ps = floor((pivotPS-ps_min)/(pivotGen-MaxIt) * (gen-MaxIt) + ps_min);
        end
        ps = max(ps_min, min(ps, size(pbest,1)));

        pCurr = pStart + (pEnd-pStart) * (gen/MaxIt);
        gen = gen + 1;
     end

     gen_count = MaxIt;
     RecordT = toc;
     [gbestval,gbestid] = min(pbestval);
     gbest = pbest(gbestid,:);
     cost1 = pbestCost1(gbestid,:);
     if isempty(history) || history(end,1) ~= MaxIt
         history = [history; MaxIt, gbestval]; %#ok<AGROW>
         if WriteFlag
             fprintf(fout,'%d\t%.15f\n',MaxIt,gbestval);
         end
     end
     if WriteFlag
        fclose(fout);
     end
end   
function y = stableLogOnePlusExp(x)
if x > 50
    y = x;
else
    y = log1p(exp(x));
end
end
function dimWeight = calcHistoricalDimWeight(labelMat,improveVec,D)
dimWeight = zeros(1,D);
if isempty(labelMat) || isempty(improveVec)
    return;
end
improveVec = improveVec(:);
validImprove = isfinite(improveVec) & improveVec > 0;
if ~any(validImprove)
    return;
end
maxImprove = max(improveVec(validImprove));
if maxImprove <= 0
    return;
end
labelMat = logical(labelMat);
for dim = 1:D
    dimSuccess = validImprove & labelMat(:,dim);
    if any(dimSuccess)
        dimWeight(dim) = mean(improveVec(dimSuccess))/maxImprove;
    end
end
dimWeight = min(1,max(0,dimWeight));
end
function [clusterPop,clusterFeature,dimMask] = buildHistoricalClusterPool(histSecondBest,histSecondBestVal,histSecondBestLabel,histSecondBestImprove,histThirdBest,histThirdBestVal,histThirdBestLabel,histThirdBestImprove,D,sampleRatio)
dimMask = false(1,D);
validSecond = isfinite(histSecondBestVal(:));
if any(validSecond)
    validSecondIdx = find(validSecond);
    [~,secondLocalIdx] = max(histSecondBestImprove(validSecondIdx));
    secondImproveIdx = validSecondIdx(secondLocalIdx);
    dimMask = dimMask | logical(histSecondBestLabel(secondImproveIdx,:));
end
validThird = isfinite(histThirdBestVal(:));
if any(validThird)
    validThirdIdx = find(validThird);
    [~,thirdLocalIdx] = max(histThirdBestImprove(validThirdIdx));
    thirdImproveIdx = validThirdIdx(thirdLocalIdx);
    dimMask = dimMask | logical(histThirdBestLabel(thirdImproveIdx,:));
end
if ~any(dimMask)
    dimMask = true(1,D);
end
clusterPop = [];
clusterImprove = [];
if any(validSecond)
    clusterPop = [clusterPop;histSecondBest(validSecond,:)];
    clusterImprove = [clusterImprove;histSecondBestImprove(validSecond)];
end
if any(validThird)
    clusterPop = [clusterPop;histThirdBest(validThird,:)];
    clusterImprove = [clusterImprove;histThirdBestImprove(validThird)];
end
if isempty(clusterPop)
    clusterPop = [histSecondBest;histThirdBest];
    clusterImprove = zeros(size(clusterPop,1),1);
end
if nargin < 10 || isempty(sampleRatio)
    sampleRatio = 1;
end
sampleRatio = min(1,max(0,sampleRatio));
maxSamples = max(2,ceil(sampleRatio*size(clusterPop,1)));
maxSamples = min(maxSamples,size(clusterPop,1));
if size(clusterPop,1) > maxSamples
    [~,sampleOrder] = sort(clusterImprove,'descend');
    keepIdx = sampleOrder(1:maxSamples);
    clusterPop = clusterPop(keepIdx,:);
end
clusterFeature = clusterPop(:,dimMask);
end

function [centers,labels,clusterIds] = buildKMeansClusterResult(featurePop)
n = size(featurePop,1);
if n < 2
    centers = [];
    labels = [];
    clusterIds = [];
    return;
end
clusterNum = min(4,n);
if exist('kmeans','file') == 2
    try
        [labels,centers] = kmeans(featurePop,clusterNum,'MaxIter',100,'Replicates',1,'EmptyAction','singleton');
        clusterIds = unique(labels);
        return;
    catch
    end
end
randOrder = randperm(n)';
labels = zeros(n,1);
labels(randOrder) = mod((0:n-1)',clusterNum) + 1;
clusterIds = unique(labels);
centers = zeros(numel(clusterIds),size(featurePop,2));
for ii = 1:numel(clusterIds)
    centers(ii,:) = mean(featurePop(labels == clusterIds(ii),:),1);
end
end
function [centers,labels,clusterIds] = buildDensityClusterResult(featurePop,epsilon)
n = size(featurePop,1);
if n < 2
    centers = [];
    labels = [];
    clusterIds = [];
    return;
end
if exist('dbscan','file') ~= 2
    centers = [];
    labels = [];
    clusterIds = [];
    return;
end
minPts = max(2,min(5,n-1));
if nargin < 2 || isempty(epsilon) || epsilon <= 0
    epsilon = 0.1;
end
labels = dbscan(featurePop,epsilon,minPts);
clusterIds = unique(labels(labels > 0));
if isempty(clusterIds)
    centers = [];
    return;
end
centers = zeros(numel(clusterIds),size(featurePop,2));
for ii = 1:numel(clusterIds)
    centers(ii,:) = mean(featurePop(labels == clusterIds(ii),:),1);
end
end

function [centers,labels,clusterIds] = buildFourClusterResult(featurePop)
n = size(featurePop,1);
targetClusterNum = 4;
if n < targetClusterNum
    centers = [];
    labels = [];
    clusterIds = [];
    return;
end
if exist('kmeans','file') == 2
    try
        [labels,centers] = kmeans(featurePop,targetClusterNum,'MaxIter',100,'Replicates',1,'EmptyAction','singleton');
        clusterIds = (1:targetClusterNum)';
        return;
    catch
    end
end
randOrder = randperm(n)';
labels = zeros(n,1);
labels(randOrder) = mod((0:n-1)',targetClusterNum) + 1;
clusterIds = (1:targetClusterNum)';
centers = zeros(targetClusterNum,size(featurePop,2));
for ii = 1:targetClusterNum
    centers(ii,:) = mean(featurePop(labels == ii,:),1);
end
end

function [xr1,xr2,xr3,xr4] = selectOneFromEachCluster(clusterPop,labels,clusterIds)
n = size(clusterPop,1);
if n == 0
    xr1 = []; xr2 = []; xr3 = []; xr4 = [];
    return;
end
if isempty(labels) || isempty(clusterIds) || numel(clusterIds) < 4
    [xr1,xr2,xr3,xr4] = randomFourRows(clusterPop,1:n);
    return;
end
clusterIds = clusterIds(:);
if numel(clusterIds) > 4
    clusterIds = clusterIds(randperm(numel(clusterIds),4));
end
xr1 = randomRowFromClusterLabel(clusterPop,labels,clusterIds(1));
xr2 = randomRowFromClusterLabel(clusterPop,labels,clusterIds(2));
xr3 = randomRowFromClusterLabel(clusterPop,labels,clusterIds(3));
xr4 = randomRowFromClusterLabel(clusterPop,labels,clusterIds(4));
end

function [xr1, xr2, xr3, xr4] = randomFourRows(pop, candidateIdx)
if isempty(candidateIdx)
    candidateIdx = 1:size(pop,1);
end
if isempty(candidateIdx)
    xr1 = []; xr2 = []; xr3 = []; xr4 = [];
    return;
end
randOrder = candidateIdx(randperm(numel(candidateIdx)));
xr1 = pop(randOrder(1),:);
if numel(randOrder) >= 2
    xr2 = pop(randOrder(2),:);
else
    xr2 = xr1;
end
if numel(randOrder) >= 3
    xr3 = pop(randOrder(3),:);
else
    xr3 = xr1;
end
if numel(randOrder) >= 4
    xr4 = pop(randOrder(4),:);
else
    xr4 = xr1;
end
end
function [xr1,xr2,xr3] = selectFarNearNearFromDensityCluster(clusterPop,centers,labels,clusterIds,queryFeature)
n = size(clusterPop,1);
if n == 0
    xr1 = [];
    xr2 = [];
    xr3 = [];
    return;
end
if isempty(centers) || isempty(labels) || isempty(clusterIds)
    [xr1,xr2,xr3] = randomThreeRows(clusterPop,1:n);
    return;
end
centerDist = sum((centers-queryFeature).^2,2);
[~,distOrder] = sort(centerDist,'ascend');
nearClusterId = clusterIds(distOrder(1));
farClusterId = clusterIds(distOrder(end));
xr1 = randomRowFromClusterLabel(clusterPop,labels,farClusterId);
[xr2,xr3] = randomTwoRowsFromClusterLabel(clusterPop,labels,nearClusterId);
end

function [xr1,xr2] = randomTwoRowsFromClusterLabel(pop,labels,clusterId)
candidateIdx = find(labels == clusterId);
if isempty(candidateIdx)
    candidateIdx = 1:size(pop,1);
end
candidateIdx = candidateIdx(randperm(numel(candidateIdx)));
xr1 = pop(candidateIdx(1),:);
if numel(candidateIdx) >= 2
    xr2 = pop(candidateIdx(2),:);
else
    xr2 = xr1;
end
end
function [xr1,xr2,xr3] = selectFarMidNearFromDensityCluster(clusterPop,centers,labels,clusterIds,queryFeature)
n = size(clusterPop,1);
if n == 0
    xr1 = [];
    xr2 = [];
    xr3 = [];
    return;
end
if isempty(centers) || isempty(labels) || isempty(clusterIds)
    [xr1,xr2,xr3] = randomThreeRows(clusterPop,1:n);
    return;
end
centerDist = sum((centers-queryFeature).^2,2);
[~,distOrder] = sort(centerDist,'ascend');
nearClusterId = clusterIds(distOrder(1));
midClusterId = clusterIds(distOrder(ceil(numel(distOrder)/2)));
farClusterId = clusterIds(distOrder(end));
xr1 = randomRowFromClusterLabel(clusterPop,labels,farClusterId);
xr2 = randomRowFromClusterLabel(clusterPop,labels,midClusterId);
xr3 = randomRowFromClusterLabel(clusterPop,labels,nearClusterId);
end

function xr = randomRowFromClusterLabel(pop,labels,clusterId)
candidateIdx = find(labels == clusterId);
if isempty(candidateIdx)
    candidateIdx = 1:size(pop,1);
end
candidateIdx = candidateIdx(randperm(numel(candidateIdx)));
xr = pop(candidateIdx(1),:);
end

function [xr1, xr2, xr3] = randomThreeRows(pop, candidateIdx)
if isempty(candidateIdx)
    candidateIdx = 1:size(pop,1);
end
if isempty(candidateIdx)
    xr1 = []; xr2 = []; xr3 = [];
    return;
end
randOrder = candidateIdx(randperm(numel(candidateIdx)));
xr1 = pop(randOrder(1),:);
if numel(randOrder) >= 2
    xr2 = pop(randOrder(2),:);
else
    xr2 = xr1;
end
if numel(randOrder) >= 3
    xr3 = pop(randOrder(3),:);
else
    xr3 = xr1;
end
end
function result = randCauchy(mu, sigma)
[m,n] = size(mu);
result = mu + sigma*tan(pi*(rand(m,n)-0.5));
end
function result = randLaplace(mu, b)
[m,n] = size(mu);
u = rand(m,n) - 0.5;
result = mu - b .* sign(u) .* log(1 - 2*abs(u));
end
function y = lappdf(x, mu, b)
% Laplace distribution probability density function
% x  : input value
% mu : location parameter
% b  : scale parameter, b > 0

if any(b(:) <= 0)
    error('Scale parameter b must be positive.');
end

y = (1 ./ (2 .* b)) .* exp(-abs(x - mu) ./ b);

end
function positiveParamWeight = buildParamWeightFromMem(paramIndex,positiveSuccessIdx,positiveMemWeight,udiff,MemNum,structureWeight)
if isempty(positiveSuccessIdx)
    positiveParamWeight = zeros(0,1);
    return;
end
positiveDimChange = std(abs(udiff(positiveSuccessIdx,:)),0,2);
dimChangeMemWeight = accumarray(paramIndex(positiveSuccessIdx),positiveDimChange,[MemNum,1],@sum,0);
dimChangeMemWeight(positiveMemWeight<=0) = 0;
if sum(dimChangeMemWeight) > 0
    dimChangeMemWeight = dimChangeMemWeight./sum(dimChangeMemWeight);
else
    dimChangeMemWeight = positiveMemWeight;
end
finalMemWeight = (1-structureWeight).*positiveMemWeight + structureWeight.*dimChangeMemWeight;
finalMemWeight(positiveMemWeight<=0) = 0;
if sum(finalMemWeight) > 0
    finalMemWeight = finalMemWeight./sum(finalMemWeight);
end
positiveParamWeight = zeros(numel(positiveSuccessIdx),1);
for memIdx = 1:MemNum
    localIdx = find(paramIndex(positiveSuccessIdx)==memIdx);
    if ~isempty(localIdx)
        positiveParamWeight(localIdx) = finalMemWeight(memIdx)./numel(localIdx);
    end
end
if sum(positiveParamWeight) > 0
    positiveParamWeight = positiveParamWeight./sum(positiveParamWeight);
end
end
