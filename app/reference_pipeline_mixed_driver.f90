! Mixed-storage Pipeline reference probe; sklearn 1.6.1 contracts.
program reference_pipeline_mixed_driver
  use sklearn_common,only:dp
  use sklearn_pipeline,only:pipeline,pipeline_step
  use sklearn_feature_composition,only:feature_union,column_transformer,composition_matrix
  use sklearn_function_transformer,only:function_transformer
  use sklearn_preprocessing,only:standard_scaler,maxabs_scaler
  use sklearn_feature_selection,only:variance_threshold
  use sklearn_linear_model,only:ridge,logistic_regression
  use sklearn_dummy,only:dummy_regressor,dummy_classifier
  use sklearn_neighbors,only:kneighbors_regressor,kneighbors_classifier
  use sklearn_kernel_ridge,only:kernel_ridge
  use sklearn_naive_bayes,only:multinomial_nb
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_feature_extraction,only:feature_string
  use sklearn_multioutput,only:multioutput_probability
  implicit none
  type(pipeline)::model,prefix
  type(composition_matrix)::train,query,back
  type(csr_matrix)::x,q
  type(feature_string),allocatable::names(:)
  type(multioutput_probability),allocatable::multi(:)
  real(dp),allocatable::xd(:,:),qd(:,:),data(:),yr(:),ym(:,:),weights(:),used_weights(:)
  real(dp),allocatable::prediction(:,:),probability(:,:),decision(:,:),scores(:),v(:)
  integer,allocatable::ptr(:),col(:),yi(:),im(:,:),iv(:),ivm(:,:)
  integer::n,p,m,nz,nq,input_storage,query_storage,layout,first,second,tail,task,weighted,operation,inverse,ios,i,calls(2)
  do
    read(*,*,iostat=ios)n,p,m,nz,nq,input_storage,query_storage,layout,first,second,tail,task,weighted,operation,inverse
    if(ios<0)exit
    if(ios/=0)error stop 'invalid mixed pipeline header'
    allocate(ptr(n+1),col(nz),data(nz));read(*,*)ptr;read(*,*)col;read(*,*)data
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(m+1),col(nq),data(nq));read(*,*)ptr;read(*,*)col;read(*,*)data
    q=csr_from_arrays(m,p,ptr,col,data);deallocate(ptr,col,data)
    xd=x%to_dense();qd=q%to_dense()
    allocate(yr(n),ym(n,2),yi(n),im(n,2),weights(n));read(*,*)yr;read(*,*)yi;read(*,*)ym;read(*,*)im;read(*,*)weights
    if(allocated(used_weights))deallocate(used_weights)
    if(weighted==1)used_weights=weights
    model=pipeline();allocate(model%steps(3));calls=0
    call setup(model%steps(1),first,'a');call setup(model%steps(2),second,'b');call setup_tail(model%steps(3))
    if(task==0)then
      if(operation==0)then
        if(input_storage==0)then
          train=model%fit_transform_mixed(xd)
        else
          train=model%fit_transform_mixed(x)
        end if
      else
        if(input_storage==0)then
          call model%fit(xd)
        else
          call model%fit(x)
        end if
      end if
      prefix=model
    else
      call fit_supervised();prefix=model%slice(1,2)
    end if
    if(task/=0.or.operation==1)then
      if(input_storage==0)then
        train=prefix%transform_mixed(xd)
      else
        train=prefix%transform_mixed(x)
      end if
    end if
    if(query_storage==0)then
      query=prefix%transform_mixed(qd)
    else
      query=prefix%transform_mixed(q)
    end if
    allocate(prediction(0,0),probability(0,0),decision(0,0),scores(0));back%dense=reshape([real(dp)::],[0,0])
    if(task/=0)call responses()
    if(inverse==1)then
      if(train%is_sparse())then
        back=prefix%inverse_transform_mixed(train%sparse)
      else
        back=prefix%inverse_transform_mixed(train%dense)
      end if
    end if
    names=prefix%get_feature_names_out()
    write(*,'(*(i0,1x))')model%n_features_in_,calls,size(names)
    do i=1,size(names)
      write(*,'(a)')names(i)%text
    end do
    call emit(train);call emit(query);call emit(back)
    call emit_dense(prediction);call emit_dense(probability);call emit_dense(decision)
    write(*,'(*(es25.17e3,1x))')scores
    deallocate(yr,ym,yi,im,weights,prediction,probability,decision,scores)
    back=composition_matrix()
  end do
contains
  recursive subroutine setup(step,code,name)
    type(pipeline_step),intent(out)::step
    integer,intent(in)::code
    character(*),intent(in)::name
    type(function_transformer)::f
    type(standard_scaler)::scale
    type(maxabs_scaler)::maxabs
    type(variance_threshold)::select
    type(pipeline)::nested
    type(feature_union)::joined
    type(column_transformer)::columns
    step%name=name
    select case(code)
    case(0)
      step%action='passthrough'
    case(1,2)
      f%check_inverse=.false.;f%feature_names_out='one-to-one'
      if(code==1)then
        f%func=>dense_dense;f%func_csr_to_dense=>sparse_dense
        f%inverse_func=>inverse_dense;f%inverse_func_csr_to_dense=>inverse_sparse
      else
        f%func_dense_to_csr=>dense_sparse;f%func_csr=>sparse_sparse
        f%inverse_func=>inverse_dense_three;f%inverse_func_csr_to_dense=>inverse_sparse_three
      end if
      allocate(step%model,source=f)
    case(3)
      scale%with_mean=.false.;allocate(step%model,source=scale)
    case(4)
      allocate(step%model,source=maxabs)
    case(5)
      allocate(step%model,source=select)
    case(6)
      allocate(nested%steps(2));call setup(nested%steps(1),2,'encode');call setup(nested%steps(2),3,'scale')
      allocate(step%model,source=nested)
    case(7)
      allocate(joined%transformer_list(2));joined%transformer_list(1)%name='nested';joined%transformer_list(2)%name='raw'
      allocate(nested%steps(2));call setup(nested%steps(1),2,'encode');call setup(nested%steps(2),3,'scale')
      allocate(joined%transformer_list(1)%model,source=nested);joined%transformer_list(2)%action='passthrough'
      allocate(step%model,source=joined)
    case(8)
      allocate(columns%transformers(1));columns%transformers(1)%name='nested';columns%transformers(1)%columns=[1,3]
      allocate(nested%steps(2));call setup(nested%steps(1),2,'encode');call setup(nested%steps(2),3,'scale')
      allocate(columns%transformers(1)%model,source=nested);columns%remainder%action='passthrough';columns%sparse_threshold=1
      allocate(step%model,source=columns)
    case default
      error stop 'invalid pipeline step code'
    end select
  end subroutine
  subroutine setup_tail(step)
    type(pipeline_step),intent(out)::step
    type(ridge)::r
    type(logistic_regression)::l
    type(dummy_regressor)::dr
    type(dummy_classifier)::dc
    type(kneighbors_regressor)::kr
    type(kneighbors_classifier)::kc
    type(kernel_ridge)::kernel
    type(multinomial_nb)::nb
    step%name='final'
    select case(tail)
    case(0)
      step%action='passthrough'
    case(1)
      r%alpha=.2_dp;r%solver='lsqr';r%tol=1.e-10_dp;allocate(step%model,source=r)
    case(2)
      l%solver='lbfgs';l%c=.7_dp;l%tol=1.e-10_dp;l%max_iter=300;allocate(step%model,source=l)
    case(3)
      allocate(step%model,source=dr)
    case(4)
      allocate(step%model,source=dc)
    case(5)
      kr%n_neighbors=3;allocate(step%model,source=kr)
    case(6)
      kc%n_neighbors=3;allocate(step%model,source=kc)
    case(7)
      kernel%alpha=.3_dp;kernel%kernel='linear';allocate(step%model,source=kernel)
    case(8)
      nb%alpha=.7_dp;allocate(step%model,source=nb)
    end select
  end subroutine
  subroutine fit_supervised()
    if(input_storage==0)then
      select case(task)
      case(1)
        call model%fit(xd,yr,used_weights)
      case(2)
        call model%fit(xd,yi,used_weights)
      case(3)
        call model%fit(xd,ym,used_weights)
      case(4)
        call model%fit(xd,im,used_weights)
      end select
    else
      select case(task)
      case(1)
        call model%fit(x,yr,used_weights)
      case(2)
        call model%fit(x,yi,used_weights)
      case(3)
        call model%fit(x,ym,used_weights)
      case(4)
        call model%fit(x,im,used_weights)
      end select
    end if
  end subroutine
  subroutine responses()
    if(query_storage==0)then
      select case(task)
      case(1)
        v=model%predict(qd);prediction=reshape(v,[m,1]);scores=[model%score(xd,yr,weights)]
      case(2)
        iv=model%predict_class(qd);prediction=reshape(real(iv,dp),[m,1]);probability=model%predict_proba(qd)
        if(tail==2)decision=model%decision_function(qd)
        scores=[model%score(xd,yi,weights)]
      case(3)
        prediction=model%predict_matrix(qd);scores=[model%score(xd,ym,weights)]
      case(4)
        ivm=model%predict_class_matrix(qd);prediction=real(ivm,dp)
        multi=model%predict_proba_multioutput(qd);probability=reshape([multi(1)%values,multi(2)%values],[m,4])
        if(operation/=2)scores=[model%score(xd,im,weights)]
      end select
    else
      select case(task)
      case(1)
        v=model%predict(q);prediction=reshape(v,[m,1]);scores=[model%score(x,yr,weights)]
      case(2)
        iv=model%predict_class(q);prediction=reshape(real(iv,dp),[m,1]);probability=model%predict_proba(q)
        if(tail==2)decision=model%decision_function(q)
        scores=[model%score(x,yi,weights)]
      case(3)
        prediction=model%predict_matrix(q);scores=[model%score(x,ym,weights)]
      case(4)
        ivm=model%predict_class_matrix(q);prediction=real(ivm,dp)
        multi=model%predict_proba_multioutput(q);probability=reshape([multi(1)%values,multi(2)%values],[m,4])
        if(operation/=2)scores=[model%score(x,im,weights)]
      end select
    end if
  end subroutine
  function dense_dense(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=2*a;calls(1)=calls(1)+1
  end function
  function sparse_dense(a)result(b)
    type(csr_matrix),intent(in)::a
    real(dp),allocatable::b(:,:)
    b=2*a%to_dense();calls(1)=calls(1)+1
  end function
  function dense_sparse(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    b=csr_from_dense(3*a);calls(2)=calls(2)+1
  end function
  function sparse_sparse(a)result(b)
    type(csr_matrix),intent(in)::a
    type(csr_matrix)::b
    b=a;b%data=3*b%data;calls(2)=calls(2)+1
  end function
  function inverse_dense(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=a/2
  end function
  function inverse_sparse(a)result(b)
    type(csr_matrix),intent(in)::a
    real(dp),allocatable::b(:,:)
    b=a%to_dense()/2
  end function
  function inverse_dense_three(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=a/3
  end function
  function inverse_sparse_three(a)result(b)
    type(csr_matrix),intent(in)::a
    real(dp),allocatable::b(:,:)
    b=a%to_dense()/3
  end function
  subroutine emit_dense(value)
    real(dp),intent(in)::value(:,:)
    type(composition_matrix)::a
    a%dense=value;call emit(a)
  end subroutine
  subroutine emit(value)
    type(composition_matrix),intent(in)::value
    if(value%is_sparse())then
      write(*,'(*(i0,1x))')1,value%n_rows(),value%n_cols(),value%sparse%nnz()
      write(*,'(*(i0,1x))')value%sparse%indptr
      write(*,'(*(i0,1x))')value%sparse%indices
      write(*,'(*(es25.17e3,1x))')value%sparse%data
    else
      write(*,'(*(i0,1x))')0,value%n_rows(),value%n_cols(),-1
      write(*,'(a)')'';write(*,'(a)')''
      write(*,'(*(es25.17e3,1x))')reshape(transpose(value%dense),[size(value%dense)])
    end if
  end subroutine
end program
