program test_sparse_tree_wrappers
 use sklearn_common,only:dp,require
 use sklearn_tree,only:decision_tree_classifier,extra_tree_classifier,decision_tree_regressor,extra_tree_regressor
 use sklearn_multioutput,only:multi_output_classifier,multi_output_regressor,classifier_chain,regressor_chain,multioutput_probability
 use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier,output_code_classifier
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 class(decision_tree_classifier),allocatable::tc
 class(decision_tree_regressor),allocatable::tr
 type(multi_output_classifier)::mc
 type(multi_output_regressor)::mr
 type(classifier_chain)::cc
 type(regressor_chain)::rc
 type(one_vs_rest_classifier)::ovr
 type(one_vs_one_classifier)::ovo
 type(output_code_classifier)::code
 type(multioutput_probability),allocatable::prob(:),denseprob(:)
 type(csr_matrix)::s,train
 real(dp)::x(18,4),yr(18,2),q(7,4),w(18),qw(7)
 integer::yc(18,2),binary(18,2),yq(7,2),i,j,c,ncases,u,kind,seed,cv
 character(512)::arg
 call get_command_argument(1,arg);u=0;ncases=8
 if(len_trim(arg)>0.and.trim(arg)/='output_code_regressor')then
  open(newunit=u,file=trim(arg),status='old');read(u,*)ncases
 end if
 do c=1,ncases
  if(u/=0)then
   read(u,*)kind,seed,cv;read(u,*)x;read(u,*)yr;read(u,*)yc;read(u,*)q;read(u,*)w
  else
   kind=1+mod(c-1,2);seed=17+mod((c-1)/2,2);cv=3*mod((c-1)/4,2)
   do i=1,18
    x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),real(mod(i,5),dp),real(mod(i*i,11),dp)]
    yr(i,:)=[2*x(i,1)-x(i,2),x(i,1)+.3_dp*x(i,3)]
    yc(i,:)=[mod(i,3),mod(i/2,2)]
   end do
   q=x([1,4,7,10,13,16,18],:);q(1,:)=0;w=1;w(:3)=0
  end if
  train=csr_from_dense(x)
  qw=[1._dp,2._dp,1._dp,0._dp,3._dp,1._dp,2._dp];binary=merge(1,0,yc==1);s=csr_from_dense(q)
  if(kind==1)then
   allocate(tc,source=decision_tree_classifier());allocate(tr,source=decision_tree_regressor())
  else
   allocate(tc,source=extra_tree_classifier());allocate(tr,source=extra_tree_regressor())
  end if
  tc%max_depth=3;tc%random_state=seed;tr%max_depth=3;tr%random_state=seed
  if(trim(arg)=='output_code_regressor')then
   call code%fit(train,yc(:,1),tr);error stop 'output code regressor accepted'
  end if
  call mr%fit(train,yr,tr,w)
  call check(mr%predict(s),mr%predict(q),'independent regression')
  call scalar(mr%score(s,yr([1,4,7,10,13,16,18],:),qw),mr%score(q,yr([1,4,7,10,13,16,18],:),qw),'independent R2')
  rc=regressor_chain();rc%order=[2,1];rc%cv=cv;call rc%fit(train,yr,tr,w)
  call check(rc%predict(s),rc%predict(q),'regressor chain')
  call scalar(rc%score(s,yr([1,4,7,10,13,16,18],:),qw),rc%score(q,yr([1,4,7,10,13,16,18],:),qw),'chain R2')
  call mc%fit(train,yc,tc,w)
  call check(real(mc%predict(s),dp),real(mc%predict(q),dp),'independent classification')
  prob=mc%predict_proba(s);denseprob=mc%predict_proba(q)
  do j=1,2
   call check(prob(j)%values,denseprob(j)%values,'independent probability')
   call check(reshape(real(prob(j)%classes,dp),[size(prob(j)%classes),1]),reshape(real(denseprob(j)%classes,dp),[size(denseprob(j)%classes),1]),'independent classes')
  end do
  cc=classifier_chain();cc%order=[2,1];cc%cv=cv;call cc%fit(train,binary,tc,w)
  call check(real(cc%predict(s),dp),real(cc%predict(q),dp),'classifier chain')
  call check(cc%predict_proba(s),cc%predict_proba(q),'classifier chain probabilities')
  yq=binary([1,4,7,10,13,16,18],:)
  call scalar(cc%score(s,yq,qw),cc%score(q,yq,qw),'classifier chain score')
  call ovr%fit(train,yc(:,1),tc)
  call vector(real(ovr%predict(s),dp),real(ovr%predict(q),dp),'OVR')
  call check(ovr%predict_proba(s),ovr%predict_proba(q),'OVR probabilities')
  call ovo%fit(train,yc(:,1),tc)
  call vector(real(ovo%predict(s),dp),real(ovo%predict(q),dp),'OVO')
  call check(ovo%decision_function(s),ovo%decision_function(q),'OVO votes')
  code=output_code_classifier();code%random_state=seed;call code%fit(train,yc(:,1),tc)
  call vector(real(code%predict(s),dp),real(code%predict(q),dp),'output code')
  call ovr%fit(train,yc(:,1),tr)
  call vector(real(ovr%predict(s),dp),real(ovr%predict(q),dp),'regression OVR')
  call ovo%fit(train,yc(:,1),tr)
  call vector(real(ovo%predict(s),dp),real(ovo%predict(q),dp),'regression OVO')
  deallocate(tc,tr)
 end do
 if(u/=0)close(u)
 print *,'sparse tree wrappers passed',ncases
contains
 subroutine check(a,b,label)
  real(dp),intent(in)::a(:,:),b(:,:)
  character(*),intent(in)::label
  real(dp),allocatable::ref(:,:)
  call require(all(shape(a)==shape(b)),label//' shape')
  call require(all(abs(a-b)<=2.e-10_dp*(1+abs(b))),label//' dense/CSR')
  if(u/=0)then
   allocate(ref(size(a,1),size(a,2)));read(u,*)ref
   if(.not.all(abs(a-ref)<=2.e-10_dp*(1+abs(ref))))then
    print *,'case',c,kind,seed,cv,trim(label);print *,'native',a;print *,'source',ref
   end if
   call require(all(abs(a-ref)<=2.e-10_dp*(1+abs(ref))),label//' sklearn')
  end if
 end subroutine
 subroutine scalar(a,b,label)
  real(dp),intent(in)::a,b
  character(*),intent(in)::label
  call check(reshape([a],[1,1]),reshape([b],[1,1]),label)
 end subroutine
 subroutine vector(a,b,label)
  real(dp),intent(in)::a(:),b(:)
  character(*),intent(in)::label
  call check(reshape(a,[size(a),1]),reshape(b,[size(b),1]),label)
 end subroutine
end program
