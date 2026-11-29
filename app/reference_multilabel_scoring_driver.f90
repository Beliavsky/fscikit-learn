program reference_multilabel_scoring_driver
 use sklearn_common,only:dp,require
 use sklearn_metrics,only:roc_auc_score,roc_auc_score_raw,average_precision_score,average_precision_score_raw
 use sklearn_scorers,only:named_scorer,get_scorer
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,multi_output_regressor,regressor_chain
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_linear_model,only:linear_regression
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 character(64)::name,average
 integer::mode,n,k,ks,nw,raw,hasmax,positive,targetkind,i
 integer,allocatable::target(:,:),trainlabels(:,:),predicted(:,:)
 integer(int64),allocatable::bits(:)
 integer(int64)::limitbits
 real(dp),allocatable::truth(:,:),score(:,:),weights(:),limit,values(:),x(:,:),prediction(:,:)
 class(*),allocatable::model
 type(gaussian_nb)::base
 type(linear_regression)::linear
 type(named_scorer)::scorer
 read(*,*)name,average
 read(*,*)mode,n,k,nw,raw,hasmax,positive,targetkind
 ks=k;if(mode<0) read(*,*)ks
 allocate(truth(n,k),score(n,ks),bits(k))
 do i=1,n
  read(*,*)bits;truth(i,:)=transfer(bits,truth(i,:))
 end do
 deallocate(bits);allocate(bits(ks))
 do i=1,n
  read(*,*)bits;score(i,:)=transfer(bits,score(i,:))
 end do
 if(nw>=0) then
  allocate(weights(nw));deallocate(bits);allocate(bits(nw))
  read(*,*)bits;weights=transfer(bits,weights)
 end if
 if(hasmax==1) then
  read(*,*)limitbits;allocate(limit);limit=transfer(limitbits,0._dp)
 end if
 if(mode<=0) then
  target=int(truth)
  if(name=='roc_auc') then
   if(raw==1) then
    values=roc_auc_score_raw(target,score,sample_weight=weights,max_fpr=limit)
   else
    values=[roc_auc_score(target,score,average=trim(average),sample_weight=weights,max_fpr=limit)]
   end if
  else
   if(mode==-2) then
    if(raw==1) then
     values=average_precision_score_raw(target(:,1),score,sample_weight=weights,pos_label=positive)
    else
     values=[average_precision_score(target(:,1),score,average=trim(average),sample_weight=weights,pos_label=positive)]
    end if
   else if(raw==1) then
    values=average_precision_score_raw(target,score,sample_weight=weights,pos_label=positive)
   else
    values=[average_precision_score(target,score,average=trim(average),sample_weight=weights,pos_label=positive)]
   end if
  end if
 else
  allocate(x(n,2))
  do i=1,n
   x(i,:)=[real(i,dp)/10,sin(real(i,dp))]
  end do
  trainlabels=int(score)
  select case(mode)
  case(1);allocate(multi_output_classifier::model)
  case(2);allocate(classifier_chain::model)
  case(3);allocate(one_vs_rest_classifier::model)
  case(4);allocate(multi_output_regressor::model)
  case(5);allocate(regressor_chain::model)
  end select
  select type(model)
  type is(multi_output_classifier)
   call model%fit(x,trainlabels,base);predicted=model%predict(x);prediction=real(predicted,dp)
  type is(classifier_chain)
   call model%fit(x,trainlabels,base);predicted=model%predict(x);prediction=real(predicted,dp)
  type is(one_vs_rest_classifier)
   call model%fit(x,trainlabels,base)
   if(model%multilabel_) then
    predicted=model%predict_indicator(x)
   else
    predicted=reshape(model%predict(x),[n,1])
   end if
   prediction=real(predicted,dp)
  type is(multi_output_regressor)
   call model%fit(x,score,linear);prediction=model%predict(x)
  type is(regressor_chain)
   call model%fit(x,score,linear);prediction=model%predict(x)
  end select
  scorer=get_scorer(trim(name))
  select case(targetkind)
  case(0);values=[scorer%score(model,x,int(truth),weights)]
  case(1);values=[scorer%score(model,x,truth,weights)]
  case(2);values=[scorer%score(model,x,truth/=0,weights)]
  end select
 end if
 write(*,*)size(values)
 write(*,'(*(es26.17e3,1x))')values
 if(mode>0) then
  do i=1,n
   write(*,'(*(es26.17e3,1x))')prediction(i,:)
  end do
 end if
end program
