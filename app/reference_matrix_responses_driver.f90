program reference_matrix_responses_driver
 use sklearn_common,only:dp,require
 use sklearn_scorers,only:named_scorer,get_scorer
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,multioutput_probability
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_sgd,only:sgd_classifier
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 character(64)::name,method
 integer::mode,basekind,n,k,nw,targetkind,i,j
 integer,allocatable::train(:,:),truth(:,:)
 integer(int64),allocatable::bits(:)
 real(dp),allocatable::x(:,:),y(:,:),weights(:),response(:,:)
 real(dp)::value
 class(*),allocatable::model
 type(gaussian_nb)::nb
 type(sgd_classifier)::sgd
 type(named_scorer)::scorer
 type(multioutput_probability),allocatable::prob(:)
 read(*,*)name,method
 read(*,*)mode,basekind,n,k,nw,targetkind
 allocate(x(n,2),y(n,k),train(n,k),bits(k))
 do i=1,n
  x(i,:)=[real(i,dp)/10,sin(real(i,dp))]
  read(*,*)bits;y(i,:)=transfer(bits,y(i,:))
 end do
 do i=1,n
  read(*,*)train(i,:)
 end do
 if(nw>=0) then
  allocate(weights(nw));deallocate(bits);allocate(bits(nw))
  read(*,*)bits;weights=transfer(bits,weights)
 end if
 sgd%max_iter=12;sgd%tol=0;sgd%random_state=42
 sgd%loss='log_loss';if(basekind==3) sgd%loss='hinge'
 select case(mode)
 case(1);allocate(multi_output_classifier::model)
 case(2);allocate(classifier_chain::model)
 case(3);allocate(one_vs_rest_classifier::model)
 end select
 select type(model)
 type is(multi_output_classifier)
  if(basekind==1) then
   call model%fit(x,train,nb)
  else
   call model%fit(x,train,sgd)
  end if
 type is(classifier_chain)
  if(basekind==1) then
   call model%fit(x,train,nb)
  else
   call model%fit(x,train,sgd)
  end if
 type is(one_vs_rest_classifier)
  if(basekind==1) then
   call model%fit(x,train,nb)
  else
   call model%fit(x,train,sgd)
  end if
 end select
 if(name=='probe') then
  select type(model)
  type is(multi_output_classifier)
   call require(method=='predict_proba','multioutput classifier has no decision function')
   prob=model%predict_proba(x)
   write(*,*)size(prob)
   do j=1,size(prob)
    write(*,*)size(prob(j)%classes),size(prob(j)%values,2)
    write(*,*)prob(j)%classes
    do i=1,n
     write(*,'(*(es26.17e3,1x))')prob(j)%values(i,:)
    end do
   end do
  type is(classifier_chain)
   if(method=='predict_proba') then
    response=model%predict_proba(x)
   else
    response=model%decision_function(x)
   end if
   write(*,*)size(response,2)
   do i=1,n
    write(*,'(*(es26.17e3,1x))')response(i,:)
   end do
  type is(one_vs_rest_classifier)
   if(method=='predict_proba') then
    response=model%predict_proba(x)
   else
    response=model%decision_function(x)
   end if
   write(*,*)size(response,2)
   do i=1,n
    write(*,'(*(es26.17e3,1x))')response(i,:)
   end do
  end select
 else
  scorer=get_scorer(trim(name))
  select case(targetkind)
  case(0);truth=int(y);value=scorer%score(model,x,truth,weights)
  case(1);value=scorer%score(model,x,y,weights)
  case(2);value=scorer%score(model,x,y/=0,weights)
  end select
  write(*,'(es26.17e3)')value
 end if
end program
