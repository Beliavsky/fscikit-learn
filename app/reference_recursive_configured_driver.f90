program reference_recursive_configured_driver
  use sklearn_common,only:dp
  use sklearn_recursive_selection,only:rfe,rfecv
  use sklearn_recursive_bases,only:recursive_train
  use sklearn_linear_model,only:ridge,logistic_regression
  use sklearn_dummy,only:dummy_regressor
  use sklearn_feature_extraction,only:feature_string
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_csr
  implicit none
  class(rfe),allocatable::model
  class(*),allocatable::base
  type(rfe)::single
  type(rfecv)::cross
  type(ridge)::reg
  type(logistic_regression)::lr
  type(dummy_regressor)::dummy
  type(csr_matrix)::a,q,zs
  type(csc_matrix)::c,cq,back
  type(feature_string),allocatable::names(:),provided(:)
  real(dp),allocatable::x(:,:),z(:,:),y(:),truth(:),mapped(:,:),inverse(:,:),prob(:,:)
  character(512),allocatable::input_names(:),fit_names(:)
  integer::n,p,m,kind,storage,use_cv,mode,cv,named,integer_target,u,o,i,prefit,action,final_kind,prototype_fitted,prototype_features
  real(dp)::value,step,score
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=u,file=trim(input),status='old')
  read(u,*)n,p,m,kind,storage,use_cv,mode,value,step,cv,named,integer_target,prefit,action
  allocate(x(n,p),z(m,p),y(n),truth(m),input_names(p));read(u,*)y;read(u,*)truth
  do i=1,n;read(u,*)x(i,:);enddo
  do i=1,m;read(u,*)z(i,:);enddo
  do i=1,p;read(u,'(a)')input_names(i);enddo
  close(u)
  if(named==1)fit_names=input_names
  reg%alpha=.7_dp;reg%solver='lsqr';reg%tol=1.e-10_dp;reg%max_iter=1000
  lr%c=.8_dp;lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500;lr%warm_start=.true.
  select case(kind)
  case(0);allocate(base,source=reg)
  case(1);allocate(base,source=lr)
  case(2);allocate(base,source=dummy)
  end select
  if(prefit==1)then
    if(kind==1)then
      call recursive_train(base,x=x,yi=nint(y))
    else
      call recursive_train(base,x=x,yr=y)
    endif
    if(action/=0)call lr%fit(x,nint(y))
  endif
  single%step=step;cross%step=step;cross%cv=cv;cross%min_features_to_select=int(value)
  if(use_cv==1)then
    allocate(model,source=cross)
  else
    allocate(model,source=single)
    if(mode==1)then
      call model%set_n_features_to_select(value)
    else
      call model%set_n_features_to_select(int(value))
    endif
  endif
  allocate(model%estimator,source=base)
  if(kind==2)then
    model%importance_getter='callback';model%importance_function=>dummy_importance
  endif
  a=csr_from_dense(x);q=csr_from_dense(z);c=csc_from_csr(a);cq=csc_from_csr(q)
  if(action==0)then
    call fit_once()
  else
    call fit_once(lr)
    if(action==2)call fit_once()
  endif
  final_kind=kind;if(action==1)final_kind=1
  prototype_fitted=0;prototype_features=0
  select type(prototype=>model%estimator)
  type is(ridge)
    prototype_fitted=merge(1,0,allocated(prototype%coef_));prototype_features=prototype%n_features_in_
  type is(logistic_regression)
    prototype_fitted=merge(1,0,allocated(prototype%coef_))
    if(allocated(prototype%coef_))prototype_features=size(prototype%coef_,2)
  type is(dummy_regressor)
    prototype_fitted=merge(1,0,prototype%n_outputs_>0);prototype_features=prototype%n_features_in_
  end select
  select case(storage)
  case(0);mapped=model%transform(z);inverse=model%inverse_transform(mapped)
  case(1);zs=model%transform(q);mapped=zs%to_dense();back=model%inverse_transform(zs);inverse=back%to_dense()
  case(2);zs=model%transform(cq);mapped=zs%to_dense();back=model%inverse_transform(zs);inverse=back%to_dense()
  end select
  names=model%get_feature_names_out();provided=model%get_feature_names_out(input_names)
  open(newunit=o,file=trim(output),status='replace')
  write(o,*)model%n_features_in_,model%n_features_;write(o,*)merge(1,0,model%support_);write(o,*)model%ranking_
  write(o,*)size(names)
  do i=1,size(names);write(o,'(a)')names(i)%text;enddo
  do i=1,size(provided);write(o,'(a)')provided(i)%text;enddo
  write(o,*)merge(1,0,allocated(model%feature_names_in_))
  write(o,*)prototype_fitted,prototype_features,merge(1,0,model%is_classifier_)
  call matrix(mapped)
  if(model%n_features_>0)call matrix(inverse)
  if(final_kind==1)then
    if(storage==0)then
      write(o,*)model%predict_classes(z);score=model%score(z,truth);prob=model%predict_proba(z)
    else
      write(o,*)model%predict_classes(q);score=model%score(q,truth);prob=model%predict_proba(q)
    endif
    call matrix(prob)
  else
    if(storage==0)then
      write(o,'(*(es25.16e3,1x))')model%predict(z)
      if(integer_target==1)then
        score=model%score(z,nint(truth))
      else
        score=model%score(z,truth)
      endif
    else
      write(o,'(*(es25.16e3,1x))')model%predict(q)
      if(integer_target==1)then
        score=model%score(q,nint(truth))
      else
        score=model%score(q,truth)
      endif
    endif
  endif
  write(o,'(es25.16e3)')score
  select type(model)
  type is(rfecv)
    write(o,*)size(model%cv_results_%n_features);write(o,*)model%cv_results_%n_features
    write(o,'(*(es25.16e3,1x))')model%cv_results_%mean_test_score
    write(o,'(*(es25.16e3,1x))')model%cv_results_%std_test_score;call matrix(model%cv_results_%split_test_score)
  end select
  close(o)
contains
  subroutine fit_once(override)
    class(*),optional,intent(in)::override
    select case(storage)
    case(0)
      if(integer_target==1)then
        if(prefit==1)then
          mapped=model%fit_transform(x,nint(y),override,fit_names)
        else
          call model%fit(x,nint(y),override,fit_names)
        endif
      else
        if(prefit==1)then
          mapped=model%fit_transform(x,y,override,fit_names)
        else
          call model%fit(x,y,override,fit_names)
        endif
      endif
    case(1)
      if(integer_target==1)then
        if(prefit==1)then
          zs=model%fit_transform(a,nint(y),override,fit_names)
        else
          call model%fit(a,nint(y),override,fit_names)
        endif
      else
        if(prefit==1)then
          zs=model%fit_transform(a,y,override,fit_names)
        else
          call model%fit(a,y,override,fit_names)
        endif
      endif
    case(2)
      if(integer_target==1)then
        if(prefit==1)then
          zs=model%fit_transform(c,nint(y),override,fit_names)
        else
          call model%fit(c,nint(y),override,fit_names)
        endif
      else
        if(prefit==1)then
          zs=model%fit_transform(c,y,override,fit_names)
        else
          call model%fit(c,y,override,fit_names)
        endif
      endif
    end select
  end subroutine
  subroutine matrix(v)
    real(dp),intent(in)::v(:,:)
    integer::i
    do i=1,size(v,1);write(o,'(*(es25.16e3,1x))')v(i,:);enddo
  end subroutine
  subroutine dummy_importance(estimator,values)
    class(*),intent(in)::estimator
    real(dp),allocatable,intent(out)::values(:,:)
    integer::j
    select type(estimator)
    type is(dummy_regressor)
      values=reshape([(real(j,dp),j=1,estimator%n_features_in_)],[1,estimator%n_features_in_])
    class default;error stop 'unexpected dummy importance model'
    end select
  end subroutine
end program
