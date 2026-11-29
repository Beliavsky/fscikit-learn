program reference_multiclass_auc_driver
 use sklearn_metrics,only:roc_auc_score,roc_auc_score_raw
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 integer::n,k,nlabels,nweights,hasmax,raw,i
 integer,allocatable::y(:),labels(:),before_y(:)
 integer(int64),allocatable::bits(:),before(:,:)
 integer(int64)::maxbits
 real(dp),allocatable::scores(:,:),weights(:),values(:),limit
 character(16)::method,average
 read(*,*)method,average
 read(*,*)n,k,nlabels,nweights,hasmax,raw
 allocate(y(n),scores(n,k),bits(k),before(n,k))
 read(*,*)y
 do i=1,n
  read(*,*)bits
  scores(i,:)=transfer(bits,scores(i,:));before(i,:)=bits
 end do
 if(nlabels>=0) then
  allocate(labels(nlabels));read(*,*)labels
 end if
 if(nweights>=0) then
  allocate(weights(nweights));deallocate(bits);allocate(bits(nweights))
  read(*,*)bits;weights=transfer(bits,weights)
 end if
 if(hasmax==1) then
  read(*,*)maxbits;allocate(limit);limit=transfer(maxbits,0._dp)
 end if
 before_y=y
 if(raw==1) then
  values=roc_auc_score_raw(y,scores,sample_weight=weights,multi_class=trim(method),labels=labels,max_fpr=limit)
 else
  values=[roc_auc_score(y,scores,average=trim(average),sample_weight=weights,multi_class=trim(method), &
    labels=labels,max_fpr=limit)]
 end if
 call require(all(y==before_y),'ROC AUC changed target')
 do i=1,n
  call require(all(transfer(scores(i,:),before(i,:))==before(i,:)),'ROC AUC changed scores')
 end do
 write(*,*)size(values)
 write(*,'(*(es26.17e3,1x))')values
end program
