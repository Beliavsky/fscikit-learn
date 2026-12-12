program reference_gp_multioutput_driver
 use sklearn_common,only:dp,require
 use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
 use sklearn_multioutput,only:multi_output_regressor,multi_output_classifier,regressor_chain,classifier_chain,multioutput_probability
 use sklearn_model_selection,only:index_split
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 class(*),allocatable::base
 type(multi_output_regressor)::reg
 type(multi_output_classifier)::clf
 type(regressor_chain)::rchain
 type(classifier_chain)::cchain
 type(multioutput_probability),allocatable::prob(:)
 type(index_split),allocatable::folds(:)
 type(csr_matrix)::sx,sq
 real(dp),allocatable::x(:,:),q(:,:),yr(:,:),truth(:,:),w(:),prediction(:,:),p(:,:),before(:,:),after(:,:)
 integer,allocatable::yc(:,:),ct(:,:),classified(:,:),order(:),widths(:),counts(:),classes(:),ids(:)
 integer::u,v,total,id,n,f,m,t,mode,family,weighted,storage,plan,ordering,method,wantprob,pattern,i,j,k,offset,chosen
 logical::unchanged
 real(dp)::score
 character(512)::input,output
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');open(newunit=v,file=trim(output),status='replace');read(u,*)total
 do id=1,total
  read(u,*)n,f,m,t,mode,family,weighted,storage,plan,ordering,method,wantprob,pattern
  allocate(x(n,f),q(m,f),yr(n,t),truth(m,t),w(n),yc(n,t),ct(m,t),order(t),widths(t),counts(t))
  read(u,*)x;read(u,*)q;read(u,*)yr;read(u,*)truth;read(u,*)w
  yc=nint(yr);ct=nint(truth);sx=csr_from_dense(x);sq=csr_from_dense(q)
  if(weighted==0)deallocate(w)
  order=[(j,j=1,t)];counts=0;chosen=0;allocate(classes(0),p(m,0))
  if(mode<=1)then
   allocate(gaussian_process_regressor::base)
   select type(base)
   type is(gaussian_process_regressor)
    base%alpha=.1_dp
    if(family==1)then
     base%normalize_y=.true.;base%amplitude=1.4_dp;base%length_scale=.7_dp
    else if(family==2)then
     base%alpha_values=.04_dp+.01_dp*mod([(j,j=1,n)],4)
    endif
    call base%fit(x,yr(:,1));before=reshape(base%predict(q),[m,1])
   end select
  else
   allocate(gaussian_process_classifier::base)
   select type(base)
   type is(gaussian_process_classifier)
    if(family==4)then
     base%amplitude=1.4_dp;base%length_scale=.7_dp;base%warm_start=.true.;base%max_iter_predict=35
    endif
    if(family==5)base%multi_class='one_vs_one'
    call base%fit(x,yc(:,1));before=base%predict_proba(q)
   end select
  endif
  if(plan==2)then
   allocate(folds(3));ids=[(j,j=1,n)]
   do k=1,3
    folds(k)%train=pack(ids,mod(ids-1,3)/=k-1);folds(k)%test=pack(ids,mod(ids-1,3)==k-1)
    folds(k)%train=[folds(k)%train(size(folds(k)%train):1:-1),folds(k)%train(:2)]
    folds(k)%test=folds(k)%test(size(folds(k)%test):1:-1)
   enddo
  endif
  select case(mode)
  case(0)
   reg=multi_output_regressor()
   if(storage==0)then
    call reg%fit(x,yr,base,w);prediction=reg%predict(q);score=reg%score(q,truth)
   else
    call reg%fit(sx,yr,base,w);prediction=reg%predict(sq);score=reg%score(sq,truth)
   endif
   do j=1,t
    select type(head=>reg%estimators_(j)%estimator_)
    type is(gaussian_process_regressor);widths(j)=head%n_features_in_
    end select
   enddo
  case(1)
   rchain=regressor_chain();rchain%random_state=17
   if(plan==1)rchain%cv=3
   if(ordering==1)rchain%order=[(j,j=t,1,-1)]
   if(ordering==2)rchain%random_order=.true.
   if(storage==0)then
    call rchain%fit(x,yr,base,w,folds);prediction=rchain%predict(q);score=rchain%score(q,truth)
   else
    call rchain%fit(sx,yr,base,w,folds);prediction=rchain%predict(sq);score=rchain%score(sq,truth)
   endif
   order=rchain%order_
   do j=1,t
    select type(head=>rchain%estimators_(j)%estimator_)
    type is(gaussian_process_regressor);widths(j)=head%n_features_in_
    end select
   enddo
  case(2)
   clf=multi_output_classifier()
   if(storage==0)then
    call clf%fit(x,yc,base,w);classified=clf%predict(q)
    if(wantprob==1)prob=clf%predict_proba(q)
   else
    call clf%fit(sx,yc,base,w);classified=clf%predict(sq)
    if(wantprob==1)prob=clf%predict_proba(sq)
   endif
   prediction=real(classified,dp);score=0
   if(pattern==0)score=clf%score(q,ct)
   do j=1,t
    counts(j)=size(clf%classes_(j)%values);classes=[classes,clf%classes_(j)%values]
    select type(head=>clf%estimators_(j)%estimator_)
    type is(gaussian_process_classifier);widths(j)=head%n_features_in_
    end select
   enddo
   if(wantprob==1)then
    deallocate(p);allocate(p(m,sum(counts)));offset=0
    do j=1,t
     p(:,offset+1:offset+counts(j))=prob(j)%values;offset=offset+counts(j)
    enddo
   endif
  case(3)
   cchain=classifier_chain();cchain%random_state=17
   if(plan==1)cchain%cv=3
   if(ordering==1)cchain%order=[(j,j=t,1,-1)]
   if(ordering==2)cchain%random_order=.true.
   select case(method)
   case(0);cchain%chain_method='predict'
   case(1);cchain%chain_method='predict_proba'
   case(2);cchain%chain_methods=[character(20)::'decision_function','predict_log_proba','predict_proba','predict']
   case(3);cchain%chain_method='decision_function'
   case(4);cchain%chain_method='predict_log_proba'
   end select
   if(storage==0)then
    call cchain%fit(x,yc,base,w,folds);classified=cchain%predict(q)
    if(wantprob==1)p=cchain%predict_proba(q)
   else
    call cchain%fit(sx,yc,base,w,folds);classified=cchain%predict(sq)
    if(wantprob==1)p=cchain%predict_proba(sq)
   endif
   prediction=real(classified,dp);score=0;order=cchain%order_
   if(pattern==0)score=cchain%score(q,ct)
   chosen=1;if(cchain%chain_method_=='predict_proba')chosen=2
   do j=1,t
    counts(j)=size(cchain%classes_(j)%values);classes=[classes,cchain%classes_(j)%values]
    select type(head=>cchain%estimators_(j)%estimator_)
    type is(gaussian_process_classifier);widths(j)=head%n_features_in_
    end select
   enddo
  end select
  select type(base)
  type is(gaussian_process_regressor);after=reshape(base%predict(q),[m,1])
  type is(gaussian_process_classifier);after=base%predict_proba(q)
  end select
  unchanged=all(before==after)
  write(v,*)id,t,size(p,2);write(v,*)prediction;write(v,*)p;write(v,*)order;write(v,*)widths
  write(v,*)counts;write(v,*)classes;write(v,*)score;write(v,*)chosen;write(v,*)merge(1,0,unchanged)
  deallocate(base,x,q,yr,truth,yc,ct,order,widths,counts,classes,p,prediction,before,after)
  if(allocated(w))deallocate(w)
  if(allocated(ids))deallocate(ids)
  if(allocated(folds))deallocate(folds)
  if(allocated(prob))deallocate(prob)
 enddo
 close(u);close(v)
end program
