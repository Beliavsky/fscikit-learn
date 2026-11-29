program reference_scorers_driver
 use sklearn_scorers,only:named_scorer,get_scorer,get_scorer_names
 use sklearn_common,only:dp
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_svm,only:linear_svc
 implicit none
 type(named_scorer)::scorer
 type(decision_tree_regressor)::regressor
 type(gaussian_nb)::classifier
 type(linear_svc)::margin
 character(64)::name
 character(64),allocatable::names(:)
 integer::task,n,weighted,i
 real(dp),allocatable::x(:,:),y(:),p(:),weights(:),prob(:,:),decision(:,:)
 integer,allocatable::labels(:),truth(:),predicted(:)
 real(dp)::value
 read(*,*) name
 if(name=='names') then
  names=get_scorer_names()
  do i=1,size(names)
   write(*,'(a)')trim(names(i))
  end do
  stop
 end if
 scorer=get_scorer(trim(name))
 read(*,*)task,n,weighted
 allocate(x(n,1),y(n),p(n),weights(n),labels(n),truth(n))
 read(*,*)x(:,1)
 read(*,*)y
 read(*,*)p
 read(*,*)weights
 if(task==0) then
  call regressor%fit(x,p)
  p=regressor%predict(x)
  if(weighted==1) then
   value=scorer%score(regressor,x,y,weights)
  else
   value=scorer%score(regressor,x,y)
  end if
  write(*,'(*(es26.17e3,1x))')value
  write(*,'(*(es26.17e3,1x))')p
 else
  labels=int(p);truth=int(y)
  if(task==1) then
   call classifier%fit(x,labels)
   predicted=classifier%predict(x);prob=classifier%predict_proba(x)
   if(weighted==1) then
    value=scorer%score(classifier,x,truth,weights)
   else
    value=scorer%score(classifier,x,truth)
   end if
   write(*,'(*(es26.17e3,1x))')value
   write(*,*)predicted
   write(*,*)classifier%classes_
   do i=1,n
    write(*,'(*(es26.17e3,1x))')prob(i,:)
   end do
  else
   margin%max_iter=1000
   call margin%fit(x,labels)
   predicted=margin%predict(x);decision=margin%decision_function(x)
   if(weighted==1) then
    value=scorer%score(margin,x,truth,weights)
   else
    value=scorer%score(margin,x,truth)
   end if
   write(*,'(*(es26.17e3,1x))')value
   write(*,*)predicted
   write(*,*)margin%classes_
   do i=1,n
    write(*,'(*(es26.17e3,1x))')decision(i,:)
   end do
  end if
 end if
end program
