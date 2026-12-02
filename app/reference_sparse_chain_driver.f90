program reference_sparse_chain_driver
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_stateless_preprocessing,only:sorted_sparse
  use sklearn_multioutput,only:regressor_chain,classifier_chain,multi_output_regressor,multi_output_classifier
  use sklearn_linear_model,only:linear_regression,ridge,passive_aggressive_regressor, &
    passive_aggressive_classifier,perceptron
  use sklearn_sgd,only:sgd_regressor,sgd_classifier
  use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
  use sklearn_neural_network,only:mlp_regressor,mlp_classifier
  use sklearn_model_selection,only:index_split
  implicit none
  type(regressor_chain)::reg
  type(classifier_chain)::clf
  type(multi_output_regressor)::reg_template
  type(multi_output_classifier)::clf_template
  type(linear_regression)::ols
  type(ridge)::rr
  type(sgd_regressor)::sr
  type(sgd_classifier)::sc
  type(passive_aggressive_regressor)::par
  type(passive_aggressive_classifier)::pac
  type(perceptron)::perc
  type(multinomial_nb)::mn
  type(bernoulli_nb)::bn
  type(complement_nb)::cn
  type(mlp_regressor)::mr
  type(mlp_classifier)::mc
  type(csr_matrix)::sx,sq,canonical,canonical_q,saved_x,saved_q
  type(index_split)::folds(3)
  class(*),allocatable::prototype
  real(dp),allocatable::x(:,:),query(:,:),ry(:,:),truth(:,:),w(:),sw(:),prediction(:,:),before(:),after(:)
  integer,allocatable::cy(:,:),ctruth(:,:),ids(:)
  integer::mode,base,n,p,m,t,order,cv,weighted,method,refit,layout,seed,i,j,k,unit,out
  character(1024)::input_path,output_path
  character(20)::response
  call get_command_argument(1,input_path);call get_command_argument(2,output_path)
  open(newunit=unit,file=trim(input_path),status='old')
  read(unit,*)mode,base,n,p,m,t,order,cv,weighted,method,refit,layout,seed
  allocate(x(n,p),query(m,p),w(n),sw(m));read(unit,*)w;read(unit,*)sw
  do i=1,n
    read(unit,*)x(i,:)
  end do
  do i=1,m
    read(unit,*)query(i,:)
  end do
  if(mode==0)then
    allocate(ry(n,t),truth(m,t))
    do i=1,n
      read(unit,*)ry(i,:)
    end do
    do i=1,m
      read(unit,*)truth(i,:)
    end do
  else
    allocate(cy(n,t),ctruth(m,t))
    do i=1,n
      read(unit,*)cy(i,:)
    end do
    do i=1,m
      read(unit,*)ctruth(i,:)
    end do
  end if
  close(unit)
  sx=make_sparse(x);sq=make_sparse(query);saved_x=sx;saved_q=sq
  canonical=sorted_sparse(sx,.true.);canonical_q=sorted_sparse(sq,.true.)
  rr%alpha=.7_dp;rr%tol=1.e-12_dp
  sr%learning_rate='constant';sr%eta0=.02_dp;sr%alpha=.001_dp;sr%max_iter=4;sr%tol=-1;sr%shuffle=.false.
  sc%learning_rate='constant';sc%eta0=.02_dp;sc%alpha=.001_dp;sc%max_iter=4;sc%tol=-1;sc%shuffle=.false.
  sc%loss='log_loss'
  par%max_iter=4;par%tol=-1;par%shuffle=.false.
  pac%max_iter=4;pac%tol=-1;pac%shuffle=.false.
  perc%max_iter=4;perc%tol=-1;perc%shuffle=.false.
  mn%alpha=.4_dp;bn%alpha=.4_dp;cn%alpha=.4_dp;cn%norm=.true.
  mr%hidden_layer_sizes=[4];mr%max_iter=3;mr%shuffle=.false.
  mc%hidden_layer_sizes=[4];mc%max_iter=3;mc%shuffle=.false.
  if(mode==0)then
    select case(base)
    case(0)
      allocate(prototype,source=ols)
    case(1)
      allocate(prototype,source=rr)
    case(2)
      allocate(prototype,source=sr)
    case(3)
      allocate(prototype,source=par)
    case(4)
      allocate(prototype,source=mr)
    end select
    call reg_template%fit(canonical,ry(:,:1),prototype)
    deallocate(prototype);allocate(prototype,source=reg_template%estimators_(1)%estimator_)
    prediction=reg_template%predict(canonical_q);before=prediction(:,1)
    reg%cv=max(cv,0);reg%random_state=seed;reg%random_order=order==2
    if(order==1)reg%order=[(i,i=t,1,-1)]
  else
    select case(base)
    case(0)
      allocate(prototype,source=mn)
    case(1)
      allocate(prototype,source=bn)
    case(2)
      allocate(prototype,source=cn)
    case(3)
      allocate(prototype,source=sc)
    case(4)
      allocate(prototype,source=perc)
    case(5)
      allocate(prototype,source=pac)
    case(6)
      allocate(prototype,source=mc)
    end select
    call clf_template%fit(canonical,cy(:,:1),prototype)
    deallocate(prototype);allocate(prototype,source=clf_template%estimators_(1)%estimator_)
    prediction=real(clf_template%predict(canonical_q),dp);before=prediction(:,1)
    select case(method)
    case(0)
      response='predict'
    case(1)
      response='predict_proba'
    case(2)
      response='predict_log_proba'
    case(3)
      response='decision_function'
    end select
    clf%cv=max(cv,0);clf%random_state=seed;clf%random_order=order==2;clf%chain_method=response
    if(order==1)clf%order=[(i,i=t,1,-1)]
  end if
  ids=[(i,i=1,n)]
  do k=1,3
    folds(k)%train=pack(ids,mod(ids-1,3)/=k-1);folds(k)%test=pack(ids,mod(ids-1,3)==k-1)
  end do
  open(newunit=out,file=trim(output_path),status='replace')
  call fit_and_record(t,cv)
  if(refit==1)then
    reg%cv=0;clf%cv=0;reg%random_order=.false.;clf%random_order=.false.
    if(allocated(reg%order))deallocate(reg%order)
    if(allocated(clf%order))deallocate(clf%order)
    call fit_and_record(1,0)
  end if
  if(mode==0)then
    select type(model=>prototype)
    class is(linear_regression)
      after=model%predict(canonical_q)
    type is(sgd_regressor)
      after=model%predict(canonical_q)
    type is(mlp_regressor)
      after=model%predict(canonical_q)
    end select
  else
    select type(model=>prototype)
    class is(multinomial_nb)
      after=real(model%predict(canonical_q),dp)
    type is(sgd_classifier)
      after=real(model%predict(canonical_q),dp)
    type is(perceptron)
      after=real(model%predict(canonical_q),dp)
    type is(passive_aggressive_classifier)
      after=real(model%predict(canonical_q),dp)
    type is(mlp_classifier)
      after=real(model%predict(canonical_q),dp)
    end select
  end if
  write(out,'(*(es25.16e3,1x))')before;write(out,'(*(es25.16e3,1x))')after
  call unchanged(sx,saved_x);call unchanged(sq,saved_q)
  close(out)
contains
  subroutine fit_and_record(outputs,cv_kind)
    integer,intent(in)::outputs,cv_kind
    if(mode==0)then
      if(cv_kind<0)then
        if(weighted==1)then
          call reg%fit(sx,ry(:,:outputs),prototype,w,folds)
        else
          call reg%fit(sx,ry(:,:outputs),prototype,splits=folds)
        end if
      else
        if(weighted==1)then
          call reg%fit(sx,ry(:,:outputs),prototype,w)
        else
          call reg%fit(sx,ry(:,:outputs),prototype)
        end if
      end if
      write(out,*)reg%n_features_in_,reg%n_outputs_;write(out,*)reg%order_
      prediction=reg%predict(sq);call matrix(prediction)
      write(out,'(*(es25.16e3,1x))')reg%score(sq,truth(:,:outputs)),reg%score(sq,truth(:,:outputs),sw)
      do j=1,outputs
        select type(model=>reg%estimators_(j)%estimator_)
        type is(passive_aggressive_regressor)
          write(out,*)1
          write(out,'(*(es25.16e3,1x))')model%coef_,model%intercept_,model%t_
        class is(linear_regression)
          write(out,*)1
          write(out,'(*(es25.16e3,1x))')model%coef_,model%intercept_,0._dp
        type is(sgd_regressor)
          write(out,*)1
          write(out,'(*(es25.16e3,1x))')model%coef_,model%intercept_,model%t_
        class default
          write(out,*)0
        end select
      end do
    else
      if(cv_kind<0)then
        if(weighted==1)then
          call clf%fit(sx,cy(:,:outputs),prototype,w,folds)
        else
          call clf%fit(sx,cy(:,:outputs),prototype,splits=folds)
        end if
      else
        if(weighted==1)then
          call clf%fit(sx,cy(:,:outputs),prototype,w)
        else
          call clf%fit(sx,cy(:,:outputs),prototype)
        end if
      end if
      write(out,*)clf%n_features_in_,clf%n_outputs_;write(out,*)clf%order_
      prediction=real(clf%predict(sq),dp);call matrix(prediction)
      write(out,'(*(es25.16e3,1x))')clf%score(sq,ctruth(:,:outputs)),clf%score(sq,ctruth(:,:outputs),sw)
      do j=1,outputs
        write(out,*)size(clf%classes_(j)%values);write(out,*)clf%classes_(j)%values
      end do
      if(base<=3.or.base==6)call matrix(clf%predict_proba(sq))
      if(base>=3.and.base<=5)call matrix(clf%decision_function(sq))
    end if
  end subroutine
  subroutine matrix(a)
    real(dp),intent(in)::a(:,:)
    integer::row
    do row=1,size(a,1)
      write(out,'(*(es25.16e3,1x))')a(row,:)
    end do
  end subroutine
  function make_sparse(a) result(value)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::value
    integer::row,col,k,ptr(size(a,1)+1),idx(size(a,1)*(2*size(a,2)+1))
    real(dp)::data(size(idx))
    if(layout==0)then
      value=csr_from_dense(a);return
    end if
    k=1
    do row=1,size(a,1)
      ptr(row)=k
      do col=size(a,2),1,-1
        idx(k:k+1)=col;data(k:k+1)=[.25_dp*a(row,col),.75_dp*a(row,col)];k=k+2
      end do
      idx(k)=1;data(k)=0;k=k+1
    end do
    ptr(size(a,1)+1)=k
    value=csr_from_arrays(size(a,1),size(a,2),ptr,idx,data)
  end function
  subroutine unchanged(a,b)
    type(csr_matrix),intent(in)::a,b
    call require(all(a%data==b%data).and.all(a%indices==b%indices).and.all(a%indptr==b%indptr), &
      'CSR chain input storage changed')
  end subroutine
end program
